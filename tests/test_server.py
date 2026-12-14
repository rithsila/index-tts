"""Non-GPU unit tests for the standalone IndexTTS-2.5 HTTP server."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import urllib.error
import urllib.request
import wave

import pytest

torch = pytest.importorskip("torch")

from indextts.server import (  # noqa: E402
    ENGINE_NAME,
    SAMPLE_RATE,
    ServerConfig,
    SpeakerRefCache,
    _is_parent_alive,
    create_server,
    main as server_main,
    parse_config,
)
from indextts.utils.common import PCM16_MAX, save_pcm_wav  # noqa: E402


def _make_sample_wav_bytes(freq_hz: float = 440.0, duration_sec: float = 0.05) -> bytes:
    num_samples = int(SAMPLE_RATE * duration_sec)
    t = torch.arange(num_samples, dtype=torch.float32) / SAMPLE_RATE
    waveform = (0.5 * torch.sin(2.0 * torch.pi * freq_hz * t)).unsqueeze(0).contiguous()
    pcm = torch.clamp(PCM16_MAX * waveform, -PCM16_MAX, PCM16_MAX)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.squeeze(0).to(torch.int16).numpy().tobytes())
    return buf.getvalue()


class FakeIndexTTS2:
    """Lightweight fake matching IndexTTS2.normalize_emo_vec and IndexTTS2.infer."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.calls: list[dict] = []
        self.normalize_calls: list[tuple[list[float], bool]] = []

    def normalize_emo_vec(self, emo_vector, apply_bias: bool = True):
        self.normalize_calls.append((list(emo_vector), apply_bias))
        vec = list(emo_vector)
        if apply_bias:
            emo_bias = [0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625]
            vec = [val * bias for val, bias in zip(vec, emo_bias)]
        emo_sum = sum(vec)
        if emo_sum > 0.8:
            scale = 0.8 / emo_sum
            vec = [val * scale for val in vec]
        return vec

    def infer(
        self,
        spk_audio_prompt,
        text,
        output_path,
        lang,
        emo_audio_prompt=None,
        emo_alpha=1.0,
        emo_vector=None,
        duration_factor=1.0,
        **generation_kwargs,
    ):
        spk_exists = bool(spk_audio_prompt and Path(spk_audio_prompt).is_file())
        emo_exists = bool(emo_audio_prompt and Path(emo_audio_prompt).is_file())
        self.calls.append(
            {
                "spk_audio_prompt": spk_audio_prompt,
                "spk_exists": spk_exists,
                "text": text,
                "output_path": output_path,
                "lang": lang,
                "emo_audio_prompt": emo_audio_prompt,
                "emo_exists": emo_exists,
                "emo_alpha": emo_alpha,
                "emo_vector": emo_vector,
                "duration_factor": duration_factor,
                "generation_kwargs": dict(generation_kwargs),
            }
        )
        t = torch.arange(int(SAMPLE_RATE * 0.05), dtype=torch.float32) / SAMPLE_RATE
        wav = (0.4 * torch.sin(2.0 * torch.pi * 330.0 * t)).unsqueeze(0).contiguous()
        save_pcm_wav(output_path, torch.clamp(PCM16_MAX * wav, -PCM16_MAX, PCM16_MAX), SAMPLE_RATE)
        return output_path


@contextmanager
def _running_server(config: ServerConfig, engine: FakeIndexTTS2, tmp_dir: Path):
    server = create_server(config, engine=engine, tmp_dir=tmp_dir)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}", server
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    content_type: str = "application/json",
) -> tuple[int, dict[str, str], bytes]:
    headers = {}
    if body is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    # Bypass shell HTTP(S)_PROXY env vars when hitting loopback 127.0.0.1 test servers.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10.0) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read()


def _post_json(url: str, payload: dict) -> tuple[int, dict[str, str], bytes]:
    return _http_request(url, method="POST", body=json.dumps(payload).encode("utf-8"))


def test_health_endpoint_reports_server_metadata(tmp_path):
    male_ref = tmp_path / "male.wav"
    male_ref.write_bytes(_make_sample_wav_bytes(220.0))

    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        cfg_path="checkpoints_25/config_khmer_v3.yaml",
        gpt_checkpoint="checkpoints_25/gpt_khmer_v3_best.pth",
        device="cpu",
        default_male_ref=str(male_ref),
        default_female_ref=str(tmp_path / "missing_female.wav"),
    )
    engine = FakeIndexTTS2(device="cpu")

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        status, headers, body = _http_request(f"{base_url}/health")

    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    data = json.loads(body.decode("utf-8"))
    assert data == {
        "status": "ok",
        "engine": ENGINE_NAME,
        "model": "indextts-2.5/gpt_khmer_v3_best",
        "cfgPath": "checkpoints_25/config_khmer_v3.yaml",
        "device": "cpu",
        "sampleRate": SAMPLE_RATE,
        "khmerSupported": True,
        "hasDefaultMaleRef": True,
        "hasDefaultFemaleRef": False,
    }


def test_synthesize_khmer_ref_base64_collapses_spaces_uses_greedy_and_caches_ref_path(tmp_path):
    ref_bytes = _make_sample_wav_bytes(300.0)
    ref_b64 = base64.b64encode(ref_bytes).decode("ascii")
    expected_digest = hashlib.sha256(ref_bytes).hexdigest()[:24]

    config = ServerConfig(host="127.0.0.1", port=0)
    engine = FakeIndexTTS2(device="mps")

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        for text in ("សួស្តី អ្នក ទាំងអស់ គ្នា", "អរគុណ ច្រើន ណាស់"):
            status, headers, wav_bytes = _post_json(
                f"{base_url}/synthesize",
                {"text": text, "lang": "km", "refAudioBase64": ref_b64},
            )
            assert status == 200
            assert headers["Content-Type"] == "audio/wav"
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == SAMPLE_RATE
                assert wf.getnframes() > 0

    assert len(engine.calls) == 2
    first, second = engine.calls

    # Khmer spaces between adjacent Khmer chars collapsed, greedy decoding applied.
    assert first["text"] == "សួស្តីអ្នកទាំងអស់គ្នា"
    assert second["text"] == "អរគុណច្រើនណាស់"
    assert first["generation_kwargs"] == {"do_sample": False, "num_beams": 1}
    assert second["generation_kwargs"] == {"do_sample": False, "num_beams": 1}

    # Exact same deterministic path string reused across calls for IndexTTS2 speaker cache hit.
    assert first["spk_audio_prompt"] == second["spk_audio_prompt"]
    assert Path(first["spk_audio_prompt"]).name == f"{expected_digest}.wav"
    assert first["spk_exists"] is True
    assert second["spk_exists"] is True

    # Temporary output WAVs cleaned up after responses.
    assert not Path(first["output_path"]).exists()
    assert not Path(second["output_path"]).exists()


def test_synthesize_gender_fallback_and_400_when_missing_ref_or_default(tmp_path):
    female_ref = tmp_path / "female.wav"
    female_ref.write_bytes(_make_sample_wav_bytes(520.0))

    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        default_male_ref="",
        default_female_ref=str(female_ref),
    )
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        ok_status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "gender": "female"},
        )
        missing_male_status, _, missing_male_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "gender": "male"},
        )
        no_ref_status, _, no_ref_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី"},
        )

    assert ok_status == 200
    assert len(engine.calls) == 1
    assert engine.calls[0]["spk_audio_prompt"] == str(female_ref)

    assert missing_male_status == 400
    assert "error" in json.loads(missing_male_body.decode("utf-8"))
    assert no_ref_status == 400
    assert "error" in json.loads(no_ref_body.decode("utf-8"))


def test_synthesize_emo_vector_normalizes_and_ignores_emo_audio(tmp_path):
    male_ref = tmp_path / "male.wav"
    male_ref.write_bytes(_make_sample_wav_bytes(240.0))
    emo_b64 = base64.b64encode(_make_sample_wav_bytes(600.0)).decode("ascii")

    config = ServerConfig(host="127.0.0.1", port=0, default_male_ref=str(male_ref))
    engine = FakeIndexTTS2()
    raw_vec = [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {
                "text": "ខឹងណាស់",
                "gender": "male",
                "emoVector": raw_vec,
                "emoAudioBase64": emo_b64,
                "durationFactor": 2.0,  # clamped to 1.40
                "doSample": True,
                "numBeams": 3,
                "stripKhmerSpaces": False,
            },
        )

    assert status == 200
    assert len(engine.normalize_calls) == 1
    assert engine.normalize_calls[0] == (raw_vec, True)

    call = engine.calls[0]
    assert call["emo_audio_prompt"] is None
    assert call["emo_alpha"] == 1.0
    assert call["emo_vector"] == pytest.approx([0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert call["duration_factor"] == 1.40
    assert call["generation_kwargs"] == {"do_sample": True, "num_beams": 3}


def test_synthesize_emo_audio_base64_and_temp_cleanup(tmp_path):
    male_ref = tmp_path / "male.wav"
    male_ref.write_bytes(_make_sample_wav_bytes(250.0))
    emo_b64 = base64.b64encode(_make_sample_wav_bytes(700.0)).decode("ascii")

    config = ServerConfig(host="127.0.0.1", port=0, default_male_ref=str(male_ref))
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {
                "text": "សួស្តី",
                "gender": "male",
                "emoAudioBase64": emo_b64,
                "durationFactor": 0.5,  # clamped to 0.75
            },
        )

    assert status == 200
    call = engine.calls[0]
    assert call["emo_vector"] is None
    assert call["emo_audio_prompt"] is not None
    assert call["emo_exists"] is True
    assert call["emo_alpha"] == 0.75
    assert call["duration_factor"] == 0.75
    # Temporary emo WAV must be deleted after the HTTP response completes.
    assert not Path(call["emo_audio_prompt"]).exists()


def test_synthesize_khmer_default_calm_when_no_emotion_provided(tmp_path):
    male_ref = tmp_path / "male.wav"
    male_ref.write_bytes(_make_sample_wav_bytes(250.0))

    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        default_male_ref=str(male_ref),
        khmer_default_calm=0.4,
    )
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "lang": "km", "gender": "male"},
        )

    assert status == 200
    assert engine.normalize_calls == [([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4], True)]
    assert engine.calls[0]["emo_audio_prompt"] is None
    assert engine.calls[0]["emo_vector"] == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4 * 0.5625])


def test_synthesize_validation_errors_return_400(tmp_path):
    male_ref = tmp_path / "male.wav"
    male_ref.write_bytes(_make_sample_wav_bytes(250.0))

    config = ServerConfig(host="127.0.0.1", port=0, default_male_ref=str(male_ref))
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        bad_json_status, _, _ = _http_request(f"{base_url}/synthesize", method="POST", body=b"{not-json")
        empty_text_status, _, _ = _post_json(f"{base_url}/synthesize", {"text": "   ", "gender": "male"})
        bad_b64_status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {"text": "hello", "lang": "en", "refAudioBase64": "!!!not-base64!!!"},
        )
        short_vec_status, _, short_vec_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "hello", "lang": "en", "gender": "male", "emoVector": [0.1] * 7},
        )

    assert bad_json_status == 400
    assert empty_text_status == 400
    assert bad_b64_status == 400
    assert short_vec_status == 400
    assert "8" in json.loads(short_vec_body.decode("utf-8"))["error"]
    assert engine.calls == []


def test_speaker_ref_cache_lru_eviction(tmp_path):
    cache = SpeakerRefCache(tmp_path / "refs", max_entries=3)
    p1 = Path(cache.get_or_write(b"speaker-1"))
    p2 = Path(cache.get_or_write(b"speaker-2"))
    p3 = Path(cache.get_or_write(b"speaker-3"))
    # Touch speaker-1 so speaker-2 becomes least recently used.
    assert Path(cache.get_or_write(b"speaker-1")) == p1
    p4 = Path(cache.get_or_write(b"speaker-4"))

    assert p1.is_file()
    assert not p2.exists()
    assert p3.is_file()
    assert p4.is_file()


def test_parse_config_flags_and_env(monkeypatch):
    monkeypatch.delenv("INDEXTTS_ALLOW_LOCAL_PATHS", raising=False)
    monkeypatch.setenv("INDEXTTS_CFG_PATH", "custom/cfg.yaml")
    monkeypatch.setenv("INDEXTTS_MODEL_DIR", "custom_ckpt")
    monkeypatch.setenv("INDEXTTS_GPT_CHECKPOINT", "custom/gpt.pth")
    monkeypatch.setenv("INDEXTTS_DEVICE", "cuda:0")
    monkeypatch.setenv("INDEXTTS_DEFAULT_MALE_REF", "/tmp/m.wav")
    monkeypatch.setenv("INDEXTTS_DEFAULT_FEMALE_REF", "/tmp/f.wav")

    cfg = parse_config(["--no-khmer-strip-spaces", "--no-khmer-greedy", "--bf16", "--khmer-default-calm", "0.3"])
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8766
    assert cfg.cfg_path == "custom/cfg.yaml"
    assert cfg.model_dir == "custom_ckpt"
    assert cfg.gpt_checkpoint == "custom/gpt.pth"
    assert cfg.device == "cuda:0"
    assert cfg.bf16 is True
    assert cfg.default_male_ref == "/tmp/m.wav"
    assert cfg.default_female_ref == "/tmp/f.wav"
    assert cfg.khmer_strip_spaces is False
    assert cfg.khmer_greedy is False
    assert cfg.khmer_default_calm == pytest.approx(0.3)
    assert cfg.allow_local_paths is False

    assert parse_config(["--allow-local-paths"]).allow_local_paths is True
    monkeypatch.setenv("INDEXTTS_ALLOW_LOCAL_PATHS", "1")
    assert parse_config([]).allow_local_paths is True
    assert parse_config(["--no-allow-local-paths"]).allow_local_paths is False


def test_local_paths_rejected_by_default(tmp_path):
    ref_wav = tmp_path / "speaker.wav"
    ref_wav.write_bytes(_make_sample_wav_bytes(260.0))
    emo_wav = tmp_path / "emo.wav"
    emo_wav.write_bytes(_make_sample_wav_bytes(500.0))

    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        default_male_ref=str(ref_wav),
    )
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        ref_status, _, ref_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "refAudioPath": str(ref_wav)},
        )
        emo_status, _, emo_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "gender": "male", "emoAudioPath": str(emo_wav)},
        )

    assert ref_status == 400
    assert emo_status == 400
    ref_err = json.loads(ref_body.decode("utf-8"))["error"]
    emo_err = json.loads(emo_body.decode("utf-8"))["error"]
    assert ref_err == "Local audio file paths are disabled; provide refAudioBase64/emoAudioBase64 instead"
    assert emo_err == "Local audio file paths are disabled; provide refAudioBase64/emoAudioBase64 instead"
    assert str(ref_wav) not in ref_err
    assert str(emo_wav) not in emo_err
    assert engine.calls == []


def test_local_paths_opt_in_and_extension_validation(tmp_path):
    ref_wav = tmp_path / "speaker.wav"
    ref_wav.write_bytes(_make_sample_wav_bytes(260.0))
    emo_wav = tmp_path / "emo.flac"
    emo_wav.write_bytes(_make_sample_wav_bytes(500.0))
    secret_txt = tmp_path / "secret.txt"
    secret_txt.write_text("not audio", encoding="utf-8")
    missing_wav = tmp_path / "missing_secret_name.wav"

    config = ServerConfig(
        host="127.0.0.1",
        port=0,
        allow_local_paths=True,
    )
    engine = FakeIndexTTS2()

    with _running_server(config, engine, tmp_path / "srv") as (base_url, _):
        ok_status, _, _ = _post_json(
            f"{base_url}/synthesize",
            {
                "text": "សួស្តី",
                "refAudioPath": str(ref_wav),
                "emoAudioPath": str(emo_wav),
            },
        )
        bad_ext_ref_status, _, bad_ext_ref_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "refAudioPath": str(secret_txt)},
        )
        bad_ext_emo_status, _, bad_ext_emo_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "refAudioPath": str(ref_wav), "emoAudioPath": "/etc/passwd"},
        )
        missing_status, _, missing_body = _post_json(
            f"{base_url}/synthesize",
            {"text": "សួស្តី", "refAudioPath": str(missing_wav)},
        )

    assert ok_status == 200
    assert len(engine.calls) == 1
    assert engine.calls[0]["spk_audio_prompt"] == str(ref_wav)
    assert engine.calls[0]["emo_audio_prompt"] == str(emo_wav)

    assert bad_ext_ref_status == 400
    assert bad_ext_emo_status == 400
    assert missing_status == 400

    bad_ref_err = json.loads(bad_ext_ref_body.decode("utf-8"))["error"]
    bad_emo_err = json.loads(bad_ext_emo_body.decode("utf-8"))["error"]
    missing_err = json.loads(missing_body.decode("utf-8"))["error"]
    assert bad_ref_err
    assert str(secret_txt) not in bad_ref_err
    assert "/etc/passwd" not in bad_emo_err
    assert str(missing_wav) not in missing_err


def test_parent_pid_flag_and_watchdog_check(monkeypatch):
    monkeypatch.delenv("INDEXTTS_PARENT_PID", raising=False)
    assert parse_config([]).parent_pid == 0
    assert parse_config(["--parent-pid", "12345"]).parent_pid == 12345

    assert _is_parent_alive(0) is True
    assert _is_parent_alive(-1) is True
    assert _is_parent_alive(os.getpid()) is True
    assert _is_parent_alive(99999999) is False

    called = False

    def _fail_factory(_config):
        nonlocal called
        called = True
        return FakeIndexTTS2()

    assert server_main(["--parent-pid", "99999999"], engine_factory=_fail_factory) == 0
    assert called is False

