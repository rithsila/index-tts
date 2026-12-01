#!/usr/bin/env python3
"""Download and format public Khmer speech datasets for IndexTTS-2.5 fine-tuning."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple
import wave
import zipfile

import librosa
import numpy as np
import requests
from tqdm import tqdm

from indextts.utils.front import TextNormalizer
from indextts.utils.km_tn import normalize_khmer_text

OPENSLR42_URL = "https://www.openslr.org/resources/42/km_kh_male.zip"
_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17ff]")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def has_khmer_text(text: str) -> bool:
    """Return True if text contains at least one Khmer Unicode character."""
    return bool(text and _KHMER_CHAR_RE.search(text))


def clean_khmer_transcript(
    text: str,
    text_normalizer: Optional[TextNormalizer] = None,
) -> str:
    """Apply Khmer punctuation cleanup and number/symbol normalization."""
    if not text:
        return ""
    tn = text_normalizer or TextNormalizer()
    cleaned = tn.clean_pattern.sub(lambda m: tn.char_rep_map[m.group()], text)
    return normalize_khmer_text(cleaned)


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
) -> Tuple[Optional[np.ndarray], float, Optional[str]]:
    """Resample, trim silence, validate duration/energy, and peak-normalize audio."""
    mono = _to_mono(audio)
    if mono.size == 0:
        return None, 0.0, "too_short"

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


def iter_fleurs_km(split: str = "train") -> Iterator[Dict[str, Any]]:
    """Stream Google FLEURS Khmer (`km_kh`) samples via Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Google FLEURS requires the 'datasets' package. "
            "Run with: uv run --with datasets python tools/prepare_khmer_dataset.py --dataset fleurs"
        ) from exc

    ds = load_dataset("google/fleurs", "km_kh", split=split)
    for idx, row in enumerate(ds):
        audio = row["audio"]
        yield {
            "id": str(row.get("id", f"fleurs_{split}_{idx:06d}")),
            "audio_path": None,
            "audio_array": np.asarray(audio["array"], dtype=np.float32),
            "sample_rate": int(audio["sampling_rate"]),
            "text": row.get("raw_transcription") or row.get("transcription", ""),
            "speaker": f"fleurs_{row.get('speaker_id', 'unknown')}",
            "source": "fleurs",
        }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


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
) -> Dict[str, Any]:
    """Clean, validate, save WAVs, and write train.jsonl, val.jsonl, and summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    text_normalizer = TextNormalizer()
    skipped: Counter[str] = Counter()
    kept: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        if limit is not None and idx >= limit:
            break

        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            skipped["empty_text"] += 1
            continue
        if not has_khmer_text(raw_text):
            skipped["no_khmer"] += 1
            continue

        cleaned_text = clean_khmer_transcript(raw_text, text_normalizer=text_normalizer)
        if not cleaned_text or not has_khmer_text(cleaned_text):
            skipped["empty_text"] += 1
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
        )
        if reason is not None or processed is None:
            skipped[reason or "audio_error"] += 1
            continue

        source = _SAFE_ID_RE.sub("_", str(item.get("source") or "km"))
        utt_id = _SAFE_ID_RE.sub("_", str(item.get("id") or f"{idx:06d}"))
        wav_rel = Path("wavs") / f"{source}_{utt_id}.wav"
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
                "lang": "km",
            }
        )

    rng = random.Random(seed)
    shuffled = list(kept)
    rng.shuffle(shuffled)

    if len(shuffled) > 1 and val_ratio > 0:
        val_count = max(1, int(round(len(shuffled) * val_ratio)))
        val_count = min(val_count, len(shuffled) - 1)
    else:
        val_count = 0

    val_rows = shuffled[:val_count]
    train_rows = shuffled[val_count:]

    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "val.jsonl", val_rows)

    total_seconds = sum(row["duration"] for row in kept)
    summary = {
        "kept": len(kept),
        "train": len(train_rows),
        "val": len(val_rows),
        "total_hours": round(total_seconds / 3600.0, 4),
        "sample_rate": sample_rate,
        "skipped": dict(sorted(skipped.items())),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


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
        required=True,
        choices=["openslr42", "fleurs", "local"],
        help="Dataset source to prepare.",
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
        help="Dataset split for --dataset fleurs (default: train).",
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
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)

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
    else:
        items = iter_fleurs_km(split=args.split)

    summary = prepare_dataset(
        items=items,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
