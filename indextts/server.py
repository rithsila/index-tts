"""Standalone HTTP server for IndexTTS-2.5 synthesis."""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit
import uuid

from indextts.utils.km_tn import collapse_khmer_word_spaces

ENGINE_NAME = "indextts-2.5"
SAMPLE_RATE = 22050
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEFAULT_CFG_PATH = "checkpoints_25/config_khmer_v3.yaml"
DEFAULT_MODEL_DIR = "checkpoints_25"
REF_CACHE_MAX_ENTRIES = 64
MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024
EMO_VECTOR_LENGTH = 8
DEFAULT_EMO_ALPHA_AUDIO = 0.75
DEFAULT_EMO_ALPHA_VECTOR = 1.0
DURATION_FACTOR_MIN = 0.75
DURATION_FACTOR_MAX = 1.40
ALLOWED_LOCAL_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a"})
LOCAL_PATHS_DISABLED_ERROR = (
    "Local audio file paths are disabled; provide refAudioBase64/emoAudioBase64 instead"
)


class RequestValidationError(ValueError):
    """Raised when an HTTP request payload fails validation (HTTP 400)."""


@dataclass
class ServerConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    cfg_path: str = DEFAULT_CFG_PATH
    model_dir: str = DEFAULT_MODEL_DIR
    gpt_checkpoint: Optional[str] = None
    device: Optional[str] = None
    bf16: bool = False
    default_male_ref: str = ""
    default_female_ref: str = ""
    khmer_strip_spaces: bool = True
    khmer_greedy: bool = True
    khmer_default_calm: float = 0.0
    allow_local_paths: bool = False
    parent_pid: int = 0


class SpeakerRefCache:
    """Content-addressed LRU WAV cache so IndexTTS2 hits cache_spk_audio_prompt."""

    def __init__(self, refs_dir: Path, max_entries: int = REF_CACHE_MAX_ENTRIES) -> None:
        self._refs_dir = refs_dir
        self._refs_dir.mkdir(parents=True, exist_ok=True)
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[str, Path] = OrderedDict()

    def get_or_write(self, audio_bytes: bytes) -> str:
        digest = hashlib.sha256(audio_bytes).hexdigest()[:24]
        target = self._refs_dir / f"{digest}.wav"

        if digest in self._entries and target.is_file():
            self._entries.move_to_end(digest)
            return str(target)

        if not target.is_file():
            tmp_path = self._refs_dir / f".{digest}.{uuid.uuid4().hex}.tmp"
            tmp_path.write_bytes(audio_bytes)
            os.replace(tmp_path, target)

        self._entries[digest] = target
        self._entries.move_to_end(digest)

        while len(self._entries) > self._max_entries:
            _, evicted = self._entries.popitem(last=False)
            try:
                evicted.unlink()
            except FileNotFoundError:
                pass

        return str(target)


class IndexTTSServerState:
    """Shared server state: config, loaded engine, inference lock, and temp dirs."""

    def __init__(
        self,
        config: ServerConfig,
        engine: Any,
        tmp_dir: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.lock = threading.Lock()
        self._owns_tmp_dir = tmp_dir is None
        if tmp_dir is None:
            self.tmp_dir = Path(tempfile.mkdtemp(prefix="indextts_server_"))
        else:
            self.tmp_dir = Path(tmp_dir)
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
        self.refs_dir = self.tmp_dir / "refs"
        self.req_tmp_dir = self.tmp_dir / "tmp"
        self.req_tmp_dir.mkdir(parents=True, exist_ok=True)
        self.ref_cache = SpeakerRefCache(self.refs_dir, max_entries=REF_CACHE_MAX_ENTRIES)

    def cleanup(self) -> None:
        if self._owns_tmp_dir:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def health_payload(self) -> dict[str, Any]:
        device_label = str(getattr(self.engine, "device", None) or self.config.device or "auto")
        return {
            "status": "ok",
            "engine": ENGINE_NAME,
            "model": _derive_model_label(self.config),
            "cfgPath": self.config.cfg_path,
            "device": device_label,
            "sampleRate": SAMPLE_RATE,
            "khmerSupported": True,
            "hasDefaultMaleRef": _is_existing_file(self.config.default_male_ref),
            "hasDefaultFemaleRef": _is_existing_file(self.config.default_female_ref),
        }


def _is_existing_file(path_value: Optional[str]) -> bool:
    return bool(path_value and os.path.isfile(path_value))


def _derive_model_label(config: ServerConfig) -> str:
    if config.gpt_checkpoint:
        stem = Path(config.gpt_checkpoint).stem
        if stem:
            return f"{ENGINE_NAME}/{stem}"
    if config.cfg_path:
        stem = Path(config.cfg_path).stem
        if stem:
            return f"{ENGINE_NAME}/{stem}"
    return ENGINE_NAME


def _default_engine_factory(config: ServerConfig) -> Any:
    # Lazy import keeps non-GPU tests fast and avoids loading checkpoints at import time.
    from indextts.infer_v2_5 import IndexTTS2

    return IndexTTS2(
        cfg_path=config.cfg_path,
        model_dir=config.model_dir,
        use_bf16=config.bf16,
        device=config.device,
        use_qwen_emo=False,
        gpt_checkpoint=config.gpt_checkpoint,
    )


def _decode_base64_audio(raw_value: Any, field_name: str) -> bytes:
    if not isinstance(raw_value, str):
        raise RequestValidationError(f"{field_name} must be a base64 string")
    cleaned = "".join(raw_value.split())
    if cleaned.lower().startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    if not cleaned:
        raise RequestValidationError(f"{field_name} is empty")
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise RequestValidationError(f"Invalid {field_name}: {exc}") from exc
    if not decoded:
        raise RequestValidationError(f"{field_name} decoded to empty audio")
    return decoded


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestValidationError(f"{field_name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise RequestValidationError(f"{field_name} must be finite")
    return result


def _parse_optional_bool(payload: dict[str, Any], key: str, default: Optional[bool]) -> Optional[bool]:
    if key not in payload or payload[key] is None:
        return default
    value = payload[key]
    if not isinstance(value, bool):
        raise RequestValidationError(f"{key} must be a boolean")
    return value


def _parse_optional_positive_int(payload: dict[str, Any], key: str) -> Optional[int]:
    if key not in payload or payload[key] is None:
        return None
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RequestValidationError(f"{key} must be a positive integer")
    return value


def _parse_emo_vector(raw_value: Any) -> list[float]:
    if not isinstance(raw_value, list) or len(raw_value) != EMO_VECTOR_LENGTH:
        raise RequestValidationError(f"emoVector must be a list of {EMO_VECTOR_LENGTH} numbers")
    return [_parse_float(item, "emoVector item") for item in raw_value]


def _is_env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _validate_local_audio_path(raw_path: Any, field_name: str, config: ServerConfig) -> str:
    if not config.allow_local_paths:
        raise RequestValidationError(LOCAL_PATHS_DISABLED_ERROR)
    if not isinstance(raw_path, str):
        raise RequestValidationError(f"{field_name} must be a string")
    suffix = Path(raw_path).suffix.lower()
    if suffix not in ALLOWED_LOCAL_AUDIO_EXTENSIONS:
        raise RequestValidationError(
            f"{field_name} must point to a supported audio file (.wav, .mp3, .flac, .ogg, .m4a)"
        )
    if not os.path.isfile(raw_path):
        raise RequestValidationError(f"{field_name} file does not exist")
    return raw_path


def _resolve_speaker_input(
    payload: dict[str, Any],
    config: ServerConfig,
) -> tuple[Optional[bytes], Optional[str]]:
    raw_b64 = payload.get("refAudioBase64")
    if raw_b64 is not None and raw_b64 != "":
        return _decode_base64_audio(raw_b64, "refAudioBase64"), None

    raw_path = payload.get("refAudioPath")
    if raw_path is not None and raw_path != "":
        return None, _validate_local_audio_path(raw_path, "refAudioPath", config)

    raw_gender = payload.get("gender")
    if raw_gender is not None and raw_gender != "":
        if not isinstance(raw_gender, str):
            raise RequestValidationError("gender must be 'male' or 'female'")
        gender = raw_gender.strip().lower()
        if gender == "male":
            if _is_existing_file(config.default_male_ref):
                return None, config.default_male_ref
            raise RequestValidationError("Missing speaker ref WAV and no default male reference WAV is configured")
        if gender == "female":
            if _is_existing_file(config.default_female_ref):
                return None, config.default_female_ref
            raise RequestValidationError("Missing speaker ref WAV and no default female reference WAV is configured")
        raise RequestValidationError(f"Unsupported gender '{raw_gender}'; expected 'male' or 'female'")

    raise RequestValidationError("Missing speaker reference WAV (provide refAudioBase64, refAudioPath, or gender)")


def _synthesize_from_payload(state: IndexTTSServerState, payload: dict[str, Any]) -> bytes:
    config = state.config

    raw_text = payload.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RequestValidationError("text is required and must be a non-empty string")

    raw_lang = payload.get("lang")
    if raw_lang is None or raw_lang == "":
        lang = "km"
    elif isinstance(raw_lang, str) and raw_lang.strip():
        lang = raw_lang.strip().lower()
    else:
        raise RequestValidationError("lang must be a non-empty string")

    strip_khmer_spaces = _parse_optional_bool(payload, "stripKhmerSpaces", config.khmer_strip_spaces)
    do_sample_override = _parse_optional_bool(payload, "doSample", None)
    num_beams_override = _parse_optional_positive_int(payload, "numBeams")

    prepared_text = raw_text.strip()
    if lang == "km" and strip_khmer_spaces:
        prepared_text = collapse_khmer_word_spaces(prepared_text).strip()
    if not prepared_text:
        raise RequestValidationError("text is empty after Khmer space cleanup")

    if "durationFactor" in payload and payload["durationFactor"] is not None:
        raw_dur = _parse_float(payload["durationFactor"], "durationFactor")
        duration_factor = max(DURATION_FACTOR_MIN, min(DURATION_FACTOR_MAX, raw_dur))
    else:
        duration_factor = 1.0

    ref_audio_bytes, ref_audio_path = _resolve_speaker_input(payload, config)

    emo_vector_raw: Optional[list[float]] = None
    emo_audio_bytes: Optional[bytes] = None
    emo_audio_path: Optional[str] = None
    using_emo_audio = False

    if "emoVector" in payload and payload["emoVector"] is not None:
        emo_vector_raw = _parse_emo_vector(payload["emoVector"])
    else:
        raw_emo_b64 = payload.get("emoAudioBase64")
        raw_emo_path = payload.get("emoAudioPath")
        if raw_emo_b64 is not None and raw_emo_b64 != "":
            emo_audio_bytes = _decode_base64_audio(raw_emo_b64, "emoAudioBase64")
            using_emo_audio = True
        elif raw_emo_path is not None and raw_emo_path != "":
            emo_audio_path = _validate_local_audio_path(raw_emo_path, "emoAudioPath", config)
            using_emo_audio = True
        elif lang == "km" and config.khmer_default_calm > 0.0:
            emo_vector_raw = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(config.khmer_default_calm)]

    default_emo_alpha = DEFAULT_EMO_ALPHA_AUDIO if using_emo_audio else DEFAULT_EMO_ALPHA_VECTOR
    if "emoAlpha" in payload and payload["emoAlpha"] is not None:
        raw_alpha = _parse_float(payload["emoAlpha"], "emoAlpha")
        emo_alpha = max(0.0, min(1.0, raw_alpha))
    else:
        emo_alpha = default_emo_alpha

    gen_kwargs: dict[str, Any] = {}
    if lang == "km" and config.khmer_greedy:
        gen_kwargs["do_sample"] = False
        gen_kwargs["num_beams"] = 1
    if do_sample_override is not None:
        gen_kwargs["do_sample"] = do_sample_override
    if num_beams_override is not None:
        gen_kwargs["num_beams"] = num_beams_override

    cleanup_paths: list[Path] = []
    try:
        if emo_audio_bytes is not None:
            tmp_emo = state.req_tmp_dir / f"emo_{uuid.uuid4().hex}.wav"
            tmp_emo.write_bytes(emo_audio_bytes)
            cleanup_paths.append(tmp_emo)
            emo_audio_prompt: Optional[str] = str(tmp_emo)
        else:
            emo_audio_prompt = emo_audio_path

        out_wav = state.req_tmp_dir / f"out_{uuid.uuid4().hex}.wav"
        cleanup_paths.append(out_wav)

        with state.lock:
            spk_prompt = (
                state.ref_cache.get_or_write(ref_audio_bytes)
                if ref_audio_bytes is not None
                else str(ref_audio_path)
            )
            if emo_vector_raw is not None:
                emo_vector = state.engine.normalize_emo_vec(emo_vector_raw, apply_bias=True)
                emo_audio_prompt = None
            else:
                emo_vector = None

            state.engine.infer(
                spk_audio_prompt=spk_prompt,
                text=prepared_text,
                output_path=str(out_wav),
                lang=lang,
                emo_audio_prompt=emo_audio_prompt,
                emo_alpha=emo_alpha,
                emo_vector=emo_vector,
                duration_factor=duration_factor,
                **gen_kwargs,
            )

        if not out_wav.is_file():
            raise RuntimeError("IndexTTS engine did not produce an output WAV file")
        wav_bytes = out_wav.read_bytes()
        if not wav_bytes:
            raise RuntimeError("IndexTTS engine produced an empty WAV file")
        return wav_bytes
    finally:
        for temp_path in cleanup_paths:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


class IndexTTSRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing GET /health and POST /synthesize."""

    server: "IndexTTSHTTPServer"

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_wav(self, wav_bytes: bytes) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav_bytes)))
        self.end_headers()
        self.wfile.write(wav_bytes)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(HTTPStatus.OK, self.server.state.health_payload())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path != "/synthesize":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            return

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing Content-Length header"})
            return
        try:
            content_length = int(raw_length)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return
        if content_length < 0 or content_length > MAX_REQUEST_BODY_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body size out of bounds (max {MAX_REQUEST_BODY_BYTES} bytes)"},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
            return

        if not isinstance(payload, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
            return

        try:
            wav_bytes = _synthesize_from_payload(self.server.state, payload)
        except RequestValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_wav(wav_bytes)


class IndexTTSHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying IndexTTSServerState and cleaning up temp files."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        state: IndexTTSServerState,
    ) -> None:
        self.state = state
        super().__init__(server_address, handler_class)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.state.cleanup()


def create_server(
    config: ServerConfig,
    *,
    engine: Any = None,
    engine_factory: Optional[Callable[[ServerConfig], Any]] = None,
    tmp_dir: Optional[Path] = None,
) -> IndexTTSHTTPServer:
    """Build an IndexTTSHTTPServer with either an injected engine or IndexTTS2."""
    if engine is None:
        factory = engine_factory or _default_engine_factory
        engine = factory(config)
    state = IndexTTSServerState(config=config, engine=engine, tmp_dir=tmp_dir)
    return IndexTTSHTTPServer((config.host, config.port), IndexTTSRequestHandler, state=state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indextts-server",
        description="Standalone HTTP server for IndexTTS-2.5 synthesis",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("INDEXTTS_HOST") or DEFAULT_HOST,
        help=f"Host interface to bind (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("INDEXTTS_PORT") or DEFAULT_PORT),
        help=f"TCP port to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--cfg-path",
        default=os.environ.get("INDEXTTS_CFG_PATH") or DEFAULT_CFG_PATH,
        help=f"Path to IndexTTS-2.5 config YAML (default: {DEFAULT_CFG_PATH})",
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("INDEXTTS_MODEL_DIR") or DEFAULT_MODEL_DIR,
        help=f"Path to checkpoint directory (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--gpt-checkpoint",
        default=os.environ.get("INDEXTTS_GPT_CHECKPOINT") or None,
        help="Optional override path to GPT checkpoint (.pth)",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("INDEXTTS_DEVICE") or None,
        help="Torch device override (e.g. cuda:0, mps, cpu)",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=False,
        help="Enable bfloat16 inference (default: False)",
    )
    parser.add_argument(
        "--default-male-ref",
        default=os.environ.get("INDEXTTS_DEFAULT_MALE_REF", ""),
        help="Default male speaker reference WAV path",
    )
    parser.add_argument(
        "--default-female-ref",
        default=os.environ.get("INDEXTTS_DEFAULT_FEMALE_REF", ""),
        help="Default female speaker reference WAV path",
    )
    parser.add_argument(
        "--khmer-strip-spaces",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Collapse spaces between Khmer characters (default: True)",
    )
    parser.add_argument(
        "--khmer-greedy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use greedy decoding (do_sample=False, num_beams=1) for Khmer (default: True)",
    )
    parser.add_argument(
        "--khmer-default-calm",
        type=float,
        default=0.0,
        help="Optional default calm emotion strength for Khmer when no emotion is supplied (default: 0.0)",
    )
    parser.add_argument(
        "--allow-local-paths",
        action=argparse.BooleanOptionalAction,
        default=_is_env_truthy("INDEXTTS_ALLOW_LOCAL_PATHS"),
        help="Allow refAudioPath/emoAudioPath local file paths (default: False; env INDEXTTS_ALLOW_LOCAL_PATHS)",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=int(os.environ.get("INDEXTTS_PARENT_PID", "0") or "0"),
        help="Exit automatically if this parent PID terminates (0 = disabled)",
    )
    return parser


def _is_parent_alive(parent_pid: int) -> bool:
    """Return True if parent PID watching is disabled or the parent process is alive."""
    if parent_pid <= 0:
        return True
    if sys.platform == "win32":
        import ctypes

        synchronize = 0x100000
        handle = ctypes.windll.kernel32.OpenProcess(synchronize, False, parent_pid)
        if not handle:
            return False
        try:
            wait_timeout = 0x00000102
            return ctypes.windll.kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(parent_pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _start_parent_watchdog(
    parent_pid: int,
    server: ThreadingHTTPServer,
    poll_interval_sec: float = 2.0,
) -> Optional[threading.Thread]:
    """Shut down cleanly when the parent process dies so port 8766 is not orphaned."""
    if parent_pid <= 0:
        return None

    def _watch() -> None:
        while _is_parent_alive(parent_pid):
            time.sleep(poll_interval_sec)
        print(
            f">> Parent process {parent_pid} exited; shutting down IndexTTS-2.5 server.",
            file=sys.stderr,
            flush=True,
        )
        try:
            # Run shutdown() on a helper thread so exiting during cold model load never deadlocks.
            shutdown_thread = threading.Thread(target=server.shutdown, daemon=True)
            shutdown_thread.start()
            shutdown_thread.join(timeout=2.0)
            server.server_close()
        finally:
            os._exit(0)

    thread = threading.Thread(target=_watch, name="indextts-parent-watchdog", daemon=True)
    thread.start()
    return thread


def parse_config(argv: Optional[list[str]] = None) -> ServerConfig:
    args = build_parser().parse_args(argv)
    return ServerConfig(
        host=args.host,
        port=args.port,
        cfg_path=args.cfg_path,
        model_dir=args.model_dir,
        gpt_checkpoint=args.gpt_checkpoint,
        device=args.device,
        bf16=bool(args.bf16),
        default_male_ref=args.default_male_ref or "",
        default_female_ref=args.default_female_ref or "",
        khmer_strip_spaces=bool(args.khmer_strip_spaces),
        khmer_greedy=bool(args.khmer_greedy),
        khmer_default_calm=float(args.khmer_default_calm),
        allow_local_paths=bool(args.allow_local_paths),
        parent_pid=int(args.parent_pid),
    )


def main(
    argv: Optional[list[str]] = None,
    *,
    engine: Any = None,
    engine_factory: Optional[Callable[[ServerConfig], Any]] = None,
) -> int:
    config = parse_config(argv)
    if config.parent_pid > 0 and not _is_parent_alive(config.parent_pid):
        return 0
    server = create_server(config, engine=engine, engine_factory=engine_factory)
    _start_parent_watchdog(config.parent_pid, server)
    host, port = server.server_address[:2]
    print(f">> IndexTTS-2.5 HTTP server listening on http://{host}:{port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
