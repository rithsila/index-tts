#!/usr/bin/env python3
"""Download and format public Khmer speech datasets for IndexTTS-2.5 fine-tuning."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple
import wave
import zipfile

import librosa
import numpy as np
import requests
from tqdm import tqdm

from indextts.utils.front import TextNormalizer
from indextts.utils.km_tn import collapse_khmer_word_spaces, normalize_khmer_text

OPENSLR42_URL = "https://www.openslr.org/resources/42/km_kh_male.zip"
_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17ff]")
_ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_CHAR_RE = re.compile(r"[A-Za-z]")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
SUPPORTED_LANGS: Tuple[str, ...] = ("km", "zh", "en", "ja", "ar", "es")


def has_khmer_text(text: str) -> bool:
    """Return True if text contains at least one Khmer Unicode character."""
    return bool(text and _KHMER_CHAR_RE.search(text))


def validate_transcript_script(text: str, lang: str = "km") -> Optional[str]:
    """Return None when transcript matches expected language script, else a skip reason."""
    if not text or not text.strip():
        return "empty_text"
    code = lang.lower().strip()
    if code == "km":
        return None if has_khmer_text(text) else "no_khmer"
    if code == "zh":
        return None if _ZH_CHAR_RE.search(text) else "wrong_script"
    if code == "en":
        return None if _EN_CHAR_RE.search(text) else "wrong_script"
    return None


def clean_khmer_transcript(
    text: str,
    text_normalizer: Optional[TextNormalizer] = None,
    collapse_khmer_spaces: bool = False,
) -> str:
    """Apply Khmer punctuation cleanup and number/symbol normalization."""
    if not text:
        return ""
    tn = text_normalizer or TextNormalizer()
    normalized = normalize_khmer_text(text)
    cleaned = tn.clean_pattern.sub(lambda m: tn.char_rep_map[m.group()], normalized)
    if collapse_khmer_spaces:
        cleaned = collapse_khmer_word_spaces(cleaned)
    return cleaned


def clean_transcript(
    text: str,
    lang: str = "km",
    text_normalizer: Optional[TextNormalizer] = None,
    collapse_khmer_spaces: bool = False,
) -> str:
    """Normalize and clean a transcript using the same pipeline as IndexTTS2 inference."""
    if not text:
        return ""
    code = lang.lower().strip()
    if code == "km":
        return clean_khmer_transcript(
            text,
            text_normalizer=text_normalizer,
            collapse_khmer_spaces=collapse_khmer_spaces,
        )
    tn = text_normalizer or TextNormalizer()
    cleaned = tn.clean_pattern.sub(lambda m: tn.char_rep_map[m.group()], text)
    if code in ("zh", "zhen", "en"):
        if tn.zh_normalizer is not None and tn.en_normalizer is not None:
            cleaned = tn.normalize(cleaned)
        cleaned = cleaned.lower()
    elif code == "es":
        cleaned = cleaned.upper()
    return re.sub(r"\s+", " ", cleaned).strip()


def save_mono_pcm16_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a mono 16-bit PCM WAV file without external audio-codec dependencies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = np.clip(clipped * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def _to_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
        return np.mean(arr, axis=0, dtype=np.float32)
    return np.mean(arr, axis=-1, dtype=np.float32)


def process_audio_array(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = 22050,
    min_duration: float = 1.0,
    max_duration: float = 15.0,
    trim_db: Optional[float] = 30.0,
    target_peak: float = 0.9,
    max_clip_ratio: Optional[float] = 0.01,
) -> Tuple[Optional[np.ndarray], float, Optional[str]]:
    """Resample, trim silence, validate clipping/duration/energy, and peak-normalize audio."""
    mono = _to_mono(audio)
    if mono.size == 0:
        return None, 0.0, "too_short"

    if max_clip_ratio is not None and max_clip_ratio > 0:
        clip_ratio = float(np.mean(np.abs(mono) >= 0.999))
        if clip_ratio > max_clip_ratio:
            return None, float(len(mono)) / float(orig_sr), "clipped"

    if int(orig_sr) != int(target_sr):
        mono = librosa.resample(mono, orig_sr=int(orig_sr), target_sr=int(target_sr))

    pre_peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    pre_rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
    if pre_peak < 1e-4 or pre_rms < 1e-4:
        return None, float(len(mono)) / float(target_sr), "too_quiet"

    if trim_db is not None and trim_db > 0:
        mono, _ = librosa.effects.trim(mono, top_db=trim_db)

    duration = float(len(mono)) / float(target_sr)
    if duration < min_duration:
        return None, duration, "too_short"
    if duration > max_duration:
        return None, duration, "too_long"

    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono * mono)))
    if peak < 1e-4 or rms < 1e-4:
        return None, duration, "too_quiet"

    normalized = np.clip(mono * (target_peak / peak), -1.0, 1.0).astype(np.float32)
    return normalized, round(duration, 3), None


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Unsafe zip entry path: {member.filename}")
        zf.extractall(dest_dir)


def download_openslr42(cache_dir: Path, url: str = OPENSLR42_URL) -> Path:
    """Download and extract OpenSLR-42 Khmer speech archive into cache_dir."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "km_kh_male.zip"
    extract_dir = cache_dir / "openslr42"

    if any(extract_dir.rglob("line_index.tsv")) if extract_dir.exists() else False:
        return extract_dir

    if not zip_path.exists():
        tmp_path = zip_path.with_suffix(".zip.part")
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            with open(tmp_path, "wb") as fout, tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                desc="Downloading OpenSLR-42",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fout.write(chunk)
                        pbar.update(len(chunk))
        tmp_path.replace(zip_path)

    _safe_extract_zip(zip_path, extract_dir)
    return extract_dir


def parse_openslr42_index(index_path: Path, wav_dir: Path) -> List[Dict[str, Any]]:
    """Parse OpenSLR-42 line_index.tsv and resolve matching WAV files."""
    wav_map = {p.stem: p for p in wav_dir.rglob("*.wav")}
    items: List[Dict[str, Any]] = []
    with open(index_path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            utt_id = parts[0].strip()
            text = parts[-1].strip()
            id_parts = utt_id.split("_")
            speaker = (
                f"openslr42_{id_parts[1]}"
                if len(id_parts) >= 2 and id_parts[0] == "khm"
                else "openslr42"
            )
            items.append(
                {
                    "id": utt_id,
                    "audio_path": wav_map.get(utt_id),
                    "audio_array": None,
                    "sample_rate": None,
                    "text": text,
                    "speaker": speaker,
                    "source": "openslr42",
                }
            )
    return items


def _resolve_clip_path(rel_or_abs: str, clips_dir: Path, tsv_dir: Path) -> Optional[Path]:
    candidate = Path(rel_or_abs)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    for base in (clips_dir, tsv_dir):
        joined = base / rel_or_abs
        if joined.exists():
            return joined
    return clips_dir / rel_or_abs


def parse_local_tsv(
    tsv_path: Path,
    clips_dir: Path,
    source: str = "local",
) -> List[Dict[str, Any]]:
    """Parse Common Voice validated.tsv or generic metadata TSV/CSV into dataset items."""
    delimiter = "," if tsv_path.suffix.lower() == ".csv" else "\t"
    items: List[Dict[str, Any]] = []
    audio_keys = ("path", "audio", "audio_path", "file")
    text_keys = ("sentence", "text", "transcript")

    with open(tsv_path, "r", encoding="utf-8", newline="") as fin:
        reader = csv.reader(fin, delimiter=delimiter)
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if not rows:
        return items

    header = [col.strip().lower() for col in rows[0]]
    audio_col = next((i for i, c in enumerate(header) if c in audio_keys), None)
    text_col = next((i for i, c in enumerate(header) if c in text_keys), None)

    if audio_col is not None and text_col is not None:
        speaker_col = next(
            (i for i, c in enumerate(header) if c in ("client_id", "speaker", "speaker_id")),
            None,
        )
        data_rows = rows[1:]
    else:
        audio_col = 0
        text_col = len(rows[0]) - 1
        speaker_col = None
        data_rows = rows

    for idx, row in enumerate(data_rows):
        if len(row) <= max(audio_col, text_col):
            continue
        rel_path = row[audio_col].strip()
        text = row[text_col].strip()
        speaker = (
            row[speaker_col].strip()
            if speaker_col is not None and len(row) > speaker_col and row[speaker_col].strip()
            else source
        )
        clip_path = _resolve_clip_path(rel_path, clips_dir, tsv_path.parent)
        utt_id = Path(rel_path).stem or f"{source}_{idx:06d}"
        items.append(
            {
                "id": utt_id,
                "audio_path": clip_path,
                "audio_array": None,
                "sample_rate": None,
                "text": text,
                "speaker": speaker,
                "source": source,
            }
        )
    return items


def _import_load_dataset() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face datasets requires the 'datasets' package. "
            "Run with: uv run --with datasets python tools/prepare_khmer_dataset.py --dataset fleurs"
        ) from exc
    return load_dataset


def _extract_hf_audio(
    audio_obj: Any,
) -> Tuple[Optional[np.ndarray], Optional[int], Optional[Path]]:
    """Extract (audio_array, sample_rate, audio_path) from HF audio payloads."""
    if audio_obj is None:
        return None, None, None

    if hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        data = samples.data
        arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
        return np.asarray(arr, dtype=np.float32), int(samples.sample_rate), None

    if isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None and audio_obj.get("sampling_rate") is not None:
            return (
                np.asarray(audio_obj["array"], dtype=np.float32),
                int(audio_obj["sampling_rate"]),
                None,
            )
        if audio_obj.get("bytes"):
            arr, sr = librosa.load(io.BytesIO(audio_obj["bytes"]), sr=None, mono=False)
            return np.asarray(arr, dtype=np.float32), int(sr), None
        if audio_obj.get("path"):
            path = Path(audio_obj["path"])
            if path.exists():
                return None, None, path
    return None, None, None


def _parse_splits(split: str) -> Tuple[str, ...]:
    if split == "all":
        return ("train", "validation", "test")
    return tuple(s.strip() for s in split.split(",") if s.strip())


def _disable_hf_audio_decode(ds: Any, audio_col: str) -> Any:
    """Disable datasets>=4.0 torchcodec decoding so audio bytes decode via librosa."""
    if not hasattr(ds, "cast_column"):
        return ds
    try:
        from datasets import Audio

        return ds.cast_column(audio_col, Audio(decode=False))
    except Exception:
        return ds


def iter_fleurs_km(
    split: str = "train",
    revision: str = "refs/convert/parquet",
) -> Iterator[Dict[str, Any]]:
    """Stream Google FLEURS Khmer (`km_kh`) samples via Hugging Face datasets."""
    load_dataset = _import_load_dataset()
    for split_name in _parse_splits(split):
        data_files = {
            split_name: f"hf://datasets/google/fleurs@{revision}/km_kh/{split_name}/*.parquet"
        }
        ds = load_dataset("parquet", data_files=data_files, split=split_name)
        ds = _disable_hf_audio_decode(ds, "audio")
        for idx, row in enumerate(ds):
            audio_array, sample_rate, audio_path = _extract_hf_audio(row.get("audio"))
            raw_spk = row.get("speaker_id")
            if raw_spk is None or str(raw_spk).strip() == "":
                raw_spk = row.get("gender", "unknown")
            row_id = row.get("id")
            utt_id = f"{split_name}_{row_id if row_id is not None else f'{idx:06d}'}"
            yield {
                "id": utt_id,
                "audio_path": audio_path,
                "audio_array": audio_array,
                "sample_rate": sample_rate,
                "text": row.get("raw_transcription") or row.get("transcription", ""),
                "speaker": f"fleurs_{raw_spk}",
                "source": "fleurs",
            }


def _get_nested(row: Dict[str, Any], path: Optional[str]) -> Any:
    """Resolve plain keys ('sentence') or dotted nested keys ('json.text')."""
    if not path:
        return None
    if path in row:
        return row[path]
    cur: Any = row
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def iter_hf_dataset(
    repo_id: str,
    config: Optional[str] = None,
    split: str = "train",
    audio_col: str = "audio",
    text_col: str = "sentence",
    speaker_col: Optional[str] = None,
    streaming: bool = False,
    revision: Optional[str] = None,
    data_files: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """Load or stream a generic Hugging Face speech dataset."""
    load_dataset = _import_load_dataset()
    source = _SAFE_ID_RE.sub("_", repo_id.split("/")[-1]).strip("_") or "hf"
    for split_name in _parse_splits(split):
        kwargs: Dict[str, Any] = {"split": split_name, "streaming": streaming}
        if revision is not None:
            kwargs["revision"] = revision
        if data_files is not None:
            kwargs["data_files"] = data_files
        ds = load_dataset(repo_id, config, **kwargs) if config else load_dataset(repo_id, **kwargs)
        ds = _disable_hf_audio_decode(ds, audio_col)
        for idx, row in enumerate(ds):
            audio_array, sample_rate, audio_path = _extract_hf_audio(_get_nested(row, audio_col))
            text = str(_get_nested(row, text_col) or "")
            raw_spk = _get_nested(row, speaker_col) if speaker_col else None
            speaker = (
                f"{source}_{raw_spk}"
                if raw_spk is not None and str(raw_spk).strip() != ""
                else source
            )
            raw_id = _get_nested(row, "sentence_id") or _get_nested(row, "id")
            utt_id = (
                str(raw_id)
                if raw_id is not None and str(raw_id).strip() != ""
                else f"{split_name}_{idx:06d}"
            )
            yield {
                "id": utt_id,
                "audio_path": audio_path,
                "audio_array": audio_array,
                "sample_rate": sample_rate,
                "text": text,
                "speaker": speaker,
                "source": source,
            }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def _split_and_write_manifests(
    rows: List[Dict[str, Any]],
    output_dir: Path,
    val_ratio: float,
    seed: int,
    extra_summary: Optional[Dict[str, Any]] = None,
    val_by_speaker: bool = False,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    if len(shuffled) > 1 and val_ratio > 0:
        val_count = max(1, int(round(len(shuffled) * val_ratio)))
        val_count = min(val_count, len(shuffled) - 1)
    else:
        val_count = 0

    val_rows: List[Dict[str, Any]] = []
    train_rows: List[Dict[str, Any]] = []
    if val_by_speaker and val_count > 0:
        by_speaker: Dict[str, List[Dict[str, Any]]] = {}
        for row in shuffled:
            spk = str(row.get("speaker") or "")
            by_speaker.setdefault(spk, []).append(row)
        if len(by_speaker) >= 2:
            speaker_keys = list(by_speaker.keys())
            rng.shuffle(speaker_keys)
            val_speakers: Set[str] = set()
            for spk in speaker_keys[:-1]:
                if len(val_rows) >= val_count:
                    break
                spk_rows = by_speaker[spk]
                if len(shuffled) - (len(val_rows) + len(spk_rows)) >= 1:
                    val_rows.extend(spk_rows)
                    val_speakers.add(spk)
            if not val_rows:
                smallest_spk = min(speaker_keys, key=lambda k: len(by_speaker[k]))
                if len(by_speaker[smallest_spk]) < len(shuffled):
                    val_rows.extend(by_speaker[smallest_spk])
                    val_speakers.add(smallest_spk)
            for spk in speaker_keys:
                if spk not in val_speakers:
                    train_rows.extend(by_speaker[spk])
        else:
            val_rows = shuffled[:val_count]
            train_rows = shuffled[val_count:]
    else:
        val_rows = shuffled[:val_count]
        train_rows = shuffled[val_count:]

    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "val.jsonl", val_rows)

    total_seconds = sum(float(row.get("duration", 0.0)) for row in rows)
    lang_seconds: Dict[str, float] = {}
    for row in rows:
        lcode = str(row.get("lang") or "km").lower()
        lang_seconds[lcode] = lang_seconds.get(lcode, 0.0) + float(row.get("duration", 0.0))
    summary: Dict[str, Any] = {
        "kept": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "total_hours": round(total_seconds / 3600.0, 4),
        "lang_hours": {k: round(v / 3600.0, 4) for k, v in sorted(lang_seconds.items())},
    }
    if extra_summary:
        summary.update(extra_summary)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def prepare_dataset(
    items: Iterable[Dict[str, Any]],
    output_dir: Path,
    sample_rate: int = 22050,
    min_duration: float = 1.0,
    max_duration: float = 15.0,
    val_ratio: float = 0.05,
    seed: int = 42,
    trim_db: Optional[float] = 30.0,
    limit: Optional[int] = None,
    collapse_khmer_spaces: bool = False,
    lang: str = "km",
    max_clip_ratio: Optional[float] = 0.01,
    min_cps: Optional[float] = None,
    max_cps: Optional[float] = None,
    max_hours: Optional[float] = None,
    val_by_speaker: bool = False,
) -> Dict[str, Any]:
    """Clean, validate, save WAVs, and write train.jsonl, val.jsonl, and summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    norm_lang = lang.lower().strip()
    text_normalizer = TextNormalizer()
    skipped: Counter[str] = Counter()
    kept: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    kept_seconds = 0.0
    max_seconds = float(max_hours) * 3600.0 if max_hours is not None else None

    for idx, item in enumerate(items):
        if limit is not None and idx >= limit:
            break
        if max_seconds is not None and kept_seconds >= max_seconds:
            break

        raw_text = str(item.get("text") or "").strip()
        script_err = validate_transcript_script(raw_text, norm_lang)
        if script_err is not None:
            skipped[script_err] += 1
            continue

        cleaned_text = clean_transcript(
            raw_text,
            lang=norm_lang,
            text_normalizer=text_normalizer,
            collapse_khmer_spaces=collapse_khmer_spaces,
        )
        post_err = validate_transcript_script(cleaned_text, norm_lang)
        if post_err is not None:
            skipped["empty_text" if post_err != "wrong_script" else post_err] += 1
            continue

        audio_array = item.get("audio_array")
        orig_sr = item.get("sample_rate")
        if audio_array is None:
            audio_path = item.get("audio_path")
            if audio_path is None or not Path(audio_path).exists():
                skipped["missing_audio"] += 1
                continue
            try:
                audio_array, orig_sr = librosa.load(str(audio_path), sr=None, mono=False)
            except Exception:
                skipped["load_error"] += 1
                continue

        processed, duration, reason = process_audio_array(
            audio_array,
            orig_sr=int(orig_sr),
            target_sr=sample_rate,
            min_duration=min_duration,
            max_duration=max_duration,
            trim_db=trim_db,
            max_clip_ratio=max_clip_ratio,
        )
        if reason is not None or processed is None:
            skipped[reason or "audio_error"] += 1
            continue

        cps = len(cleaned_text.replace(" ", "")) / max(duration, 1e-6)
        if min_cps is not None and cps < min_cps:
            skipped["cps_too_low"] += 1
            continue
        if max_cps is not None and cps > max_cps:
            skipped["cps_too_high"] += 1
            continue

        source = _SAFE_ID_RE.sub("_", str(item.get("source") or norm_lang))
        utt_id = _SAFE_ID_RE.sub("_", str(item.get("id") or f"{idx:06d}"))
        full_id = f"{source}_{utt_id}"
        if full_id in seen_ids:
            utt_id = f"{utt_id}_{idx:06d}"
            full_id = f"{source}_{utt_id}"
        seen_ids.add(full_id)

        wav_rel = Path("wavs") / f"{full_id}.wav"
        save_mono_pcm16_wav(output_dir / wav_rel, processed, sample_rate)

        kept.append(
            {
                "id": utt_id,
                "audio_path": wav_rel.as_posix(),
                "text": cleaned_text,
                "raw_text": raw_text,
                "duration": duration,
                "sample_rate": sample_rate,
                "speaker": str(item.get("speaker") or source),
                "source": source,
                "lang": norm_lang,
            }
        )
        kept_seconds += float(duration)

    return _split_and_write_manifests(
        kept,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
        val_by_speaker=val_by_speaker,
        extra_summary={
            "sample_rate": sample_rate,
            "skipped": dict(sorted(skipped.items())),
        },
    )


def merge_datasets(
    input_dirs: List[Path],
    output_dir: Path,
    val_ratio: float = 0.05,
    seed: int = 42,
    collapse_khmer_spaces: bool = False,
    val_by_speaker: bool = False,
) -> Dict[str, Any]:
    """Merge multiple prepared dataset folders into a single deduplicated dataset."""
    for src_dir in input_dirs:
        if not src_dir.exists():
            raise FileNotFoundError(f"Prepared dataset directory not found: {src_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    kept: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    skipped: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    for src_dir in input_dirs:
        for manifest_name in ("train.jsonl", "val.jsonl"):
            manifest_path = src_dir / manifest_name
            if not manifest_path.exists():
                continue
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                src_wav = Path(row["audio_path"])
                if not src_wav.is_absolute():
                    src_wav = src_dir / src_wav
                if not src_wav.exists():
                    skipped["missing_audio"] += 1
                    continue

                source = _SAFE_ID_RE.sub("_", str(row.get("source") or src_dir.name))
                raw_id = _SAFE_ID_RE.sub("_", str(row.get("id") or ""))
                merged_id = raw_id if raw_id.startswith(f"{source}_") else f"{source}_{raw_id}"
                if merged_id in seen_ids:
                    skipped["duplicate_id"] += 1
                    continue
                seen_ids.add(merged_id)

                wav_rel = Path("wavs") / f"{merged_id}.wav"
                dst_wav = output_dir / wav_rel
                if dst_wav.exists() or dst_wav.is_symlink():
                    dst_wav.unlink()
                try:
                    os.link(src_wav, dst_wav)
                except OSError:
                    shutil.copy2(src_wav, dst_wav)

                new_row = dict(row)
                new_row["id"] = merged_id
                new_row["audio_path"] = wav_rel.as_posix()
                new_row["source"] = source
                new_row["lang"] = row.get("lang", "km")
                if collapse_khmer_spaces:
                    new_row["text"] = collapse_khmer_word_spaces(str(new_row.get("text") or ""))
                kept.append(new_row)
                source_counts[source] += 1

    return _split_and_write_manifests(
        kept,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
        val_by_speaker=val_by_speaker,
        extra_summary={
            "sources": dict(sorted(source_counts.items())),
            "skipped": dict(sorted(skipped.items())),
        },
    )


def _find_openslr42_index(root: Path) -> Path:
    matches = sorted(root.rglob("line_index.tsv"))
    if not matches:
        raise FileNotFoundError(f"Could not find line_index.tsv under {root}")
    return matches[0]


def _find_local_tsv(root: Path) -> Path:
    for name in ("validated.tsv", "metadata.tsv", "metadata.csv", "line_index.tsv"):
        candidate = root / name
        if candidate.exists():
            return candidate
    matches = sorted(root.glob("*.tsv")) + sorted(root.glob("*.csv"))
    if not matches:
        raise FileNotFoundError(f"Could not find TSV/CSV metadata file under {root}")
    return matches[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and format Khmer speech datasets for IndexTTS-2.5 fine-tuning."
    )
    parser.add_argument(
        "--dataset",
        required=False,
        default=None,
        choices=["openslr42", "fleurs", "hf", "local"],
        help="Dataset source to prepare.",
    )
    parser.add_argument(
        "--merge",
        nargs="+",
        type=Path,
        default=None,
        help="Merge two or more prepared dataset directories into --output-dir.",
    )
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="Hugging Face dataset repo id for --dataset hf (e.g. sengtha/iany-khmer-voice).",
    )
    parser.add_argument(
        "--hf-config",
        default=None,
        help="Optional Hugging Face dataset config name for --dataset hf.",
    )
    parser.add_argument(
        "--audio-col",
        default="audio",
        help="Audio column name for --dataset hf (default: audio).",
    )
    parser.add_argument(
        "--text-col",
        default="sentence",
        help="Transcript column name for --dataset hf (default: sentence).",
    )
    parser.add_argument(
        "--speaker-col",
        default=None,
        help="Optional speaker column name for --dataset hf.",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream Hugging Face dataset rows instead of downloading the full repo.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face dataset git revision or branch.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder with local audio + TSV, or pre-downloaded OpenSLR-42 files.",
    )
    parser.add_argument(
        "--tsv",
        type=Path,
        default=None,
        help="Optional explicit metadata TSV/CSV path for --dataset local.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/khmer_dataset"),
        help="Destination folder for wavs/, train.jsonl, val.jsonl, and summary.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/khmer_raw"),
        help="Cache folder for downloaded archives.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split for --dataset fleurs or --dataset hf (use 'all' for train+validation+test).",
    )
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=15.0)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of raw items to process (for quick test runs).",
    )
    parser.add_argument(
        "--lang",
        default="km",
        choices=list(SUPPORTED_LANGS),
        help="Target language code for text validation/normalization (default: km).",
    )
    parser.add_argument(
        "--hf-data-files",
        default=None,
        help="Optional HF data_files glob pattern for --dataset hf (e.g. 'EN/*.tar').",
    )
    parser.add_argument(
        "--max-clip-ratio",
        type=float,
        default=0.01,
        help="Reject clips where more than this fraction of samples saturate >= 0.999.",
    )
    parser.add_argument(
        "--min-cps",
        type=float,
        default=None,
        help="Optional minimum non-space characters per second filter.",
    )
    parser.add_argument(
        "--max-cps",
        type=float,
        default=None,
        help="Optional maximum non-space characters per second filter.",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Stop preparing after collecting this many hours (useful for streaming replay).",
    )
    parser.add_argument(
        "--val-by-speaker",
        action="store_true",
        help="Hold out whole speakers into val.jsonl when multiple speakers exist.",
    )
    parser.add_argument(
        "--collapse-khmer-spaces",
        action="store_true",
        help="Collapse spaces inserted between adjacent Khmer characters.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)

    if args.merge and args.dataset:
        raise ValueError("Use either --merge or --dataset, not both.")
    if not args.merge and not args.dataset:
        raise ValueError("Provide either --dataset or --merge.")

    if args.merge:
        summary = merge_datasets(
            input_dirs=args.merge,
            output_dir=args.output_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            collapse_khmer_spaces=args.collapse_khmer_spaces,
            val_by_speaker=args.val_by_speaker,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return summary

    if args.dataset == "openslr42":
        root = args.input_dir if args.input_dir is not None else download_openslr42(args.cache_dir)
        index_path = _find_openslr42_index(root)
        items: Iterable[Dict[str, Any]] = parse_openslr42_index(index_path, index_path.parent)
    elif args.dataset == "local":
        if args.input_dir is None and args.tsv is None:
            raise ValueError("--dataset local requires --input-dir or --tsv")
        tsv_path = args.tsv if args.tsv is not None else _find_local_tsv(args.input_dir)
        clips_dir = args.input_dir if args.input_dir is not None else tsv_path.parent
        if (clips_dir / "clips").is_dir():
            clips_dir = clips_dir / "clips"
        items = parse_local_tsv(tsv_path, clips_dir)
    elif args.dataset == "hf":
        if not args.hf_repo:
            raise ValueError("--dataset hf requires --hf-repo")
        items = iter_hf_dataset(
            repo_id=args.hf_repo,
            config=args.hf_config,
            split=args.split,
            audio_col=args.audio_col,
            text_col=args.text_col,
            speaker_col=args.speaker_col,
            streaming=args.streaming,
            revision=args.revision,
            data_files=args.hf_data_files,
        )
    else:
        items = iter_fleurs_km(
            split=args.split,
            revision=args.revision or "refs/convert/parquet",
        )

    summary = prepare_dataset(
        items=items,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
        collapse_khmer_spaces=args.collapse_khmer_spaces,
        lang=args.lang,
        max_clip_ratio=args.max_clip_ratio,
        min_cps=args.min_cps,
        max_cps=args.max_cps,
        max_hours=args.max_hours,
        val_by_speaker=args.val_by_speaker,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
