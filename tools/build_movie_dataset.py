#!/usr/bin/env python3
"""Build a clean Khmer TTS dataset from movie/drama vocal tracks."""

from __future__ import annotations

import argparse
from collections import Counter
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import librosa
import numpy as np
from tqdm import tqdm

from indextts.utils.front import TextNormalizer
from tools.prepare_khmer_dataset import (
    _SAFE_ID_RE,
    _split_and_write_manifests,
    clean_khmer_transcript,
    has_khmer_text,
    process_audio_array,
    save_mono_pcm16_wav,
)

AUDIO_EXTENSIONS: Tuple[str, ...] = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
DEFAULT_PYANNOTE_MODEL = "pyannote/speaker-diarization-community-1"
_PYANNOTE_PIPELINE_CACHE: Dict[Tuple[str, str, str], Any] = {}


def discover_audio_files(input_dir: Path) -> List[Path]:
    """Return sorted audio file paths from a file or directory tree."""
    root = Path(input_dir)
    if root.is_file():
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    ext_set = set(AUDIO_EXTENSIONS)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ext_set)


def _subtract_bad_intervals(
    start: float,
    end: float,
    bad_intervals: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    pieces: List[Tuple[float, float]] = [(start, end)]
    for bad_s, bad_e in bad_intervals:
        next_pieces: List[Tuple[float, float]] = []
        for seg_s, seg_e in pieces:
            if bad_e <= seg_s or bad_s >= seg_e:
                next_pieces.append((seg_s, seg_e))
            else:
                if bad_s > seg_s:
                    next_pieces.append((seg_s, bad_s))
                if bad_e < seg_e:
                    next_pieces.append((bad_e, seg_e))
        pieces = next_pieces
    return pieces


def remove_overlapping_intervals(
    turns: Sequence[Tuple[float, float, str]],
    overlap_pad: float = 0.05,
) -> List[Tuple[float, float, str]]:
    """Drop all intervals where two or more distinct speakers overlap."""
    valid = [(float(s), float(e), str(spk)) for s, e, spk in turns if float(e) > float(s)]
    if len(valid) <= 1:
        return valid

    points = sorted({t for s, e, _ in valid for t in (s, e)})
    raw_bad: List[Tuple[float, float]] = []
    for t0, t1 in zip(points[:-1], points[1:]):
        if t1 <= t0:
            continue
        active_spks = {spk for s, e, spk in valid if s <= t0 and t1 <= e}
        if len(active_spks) >= 2:
            raw_bad.append((max(0.0, t0 - overlap_pad), t1 + overlap_pad))

    if not raw_bad:
        return sorted(valid, key=lambda x: (x[0], x[1]))

    raw_bad.sort()
    merged_bad: List[Tuple[float, float]] = [raw_bad[0]]
    for bs, be in raw_bad[1:]:
        prev_s, prev_e = merged_bad[-1]
        if bs <= prev_e:
            merged_bad[-1] = (prev_s, max(prev_e, be))
        else:
            merged_bad.append((bs, be))

    clean_turns: List[Tuple[float, float, str]] = []
    for s, e, spk in valid:
        for seg_s, seg_e in _subtract_bad_intervals(s, e, merged_bad):
            if seg_e > seg_s:
                clean_turns.append((seg_s, seg_e, spk))
    return sorted(clean_turns, key=lambda x: (x[0], x[1]))


def merge_and_bound_segments(
    turns: Sequence[Tuple[float, float, str]],
    min_duration: float = 1.5,
    max_duration: float = 14.0,
    merge_gap: float = 0.4,
) -> List[Tuple[float, float, str]]:
    """Merge short adjacent same-speaker gaps, split long turns, and filter short clips."""
    valid = sorted(
        ((float(s), float(e), str(spk)) for s, e, spk in turns if float(e) > float(s)),
        key=lambda x: (x[0], x[1]),
    )
    if not valid:
        return []

    merged: List[Tuple[float, float, str]] = [valid[0]]
    for s, e, spk in valid[1:]:
        prev_s, prev_e, prev_spk = merged[-1]
        if (
            spk == prev_spk
            and (s - prev_e) <= merge_gap
            and (max(e, prev_e) - prev_s) <= max_duration
        ):
            merged[-1] = (prev_s, max(prev_e, e), prev_spk)
        else:
            merged.append((s, e, spk))

    bounded: List[Tuple[float, float, str]] = []
    for s, e, spk in merged:
        dur = e - s
        if dur < min_duration:
            continue
        if dur <= max_duration:
            bounded.append((round(s, 3), round(e, 3), spk))
            continue
        n_chunks = int(math.ceil(dur / max_duration))
        chunk_len = dur / float(n_chunks)
        for idx in range(n_chunks):
            cs = s + idx * chunk_len
            ce = e if idx == n_chunks - 1 else s + (idx + 1) * chunk_len
            if (ce - cs) >= min_duration:
                bounded.append((round(cs, 3), round(ce, 3), spk))
    return bounded


def segment_audio_vad(
    audio: np.ndarray,
    sr: int,
    min_duration: float = 1.5,
    max_duration: float = 14.0,
    merge_gap: float = 0.4,
    top_db: float = 28.0,
) -> List[Tuple[float, float, str]]:
    """Split vocal audio into single-speaker candidate turns using energy VAD."""
    if audio.size == 0 or sr <= 0:
        return []
    intervals = librosa.effects.split(audio, top_db=top_db)
    raw_turns = [
        (float(start) / float(sr), float(end) / float(sr), "spk0")
        for start, end in intervals
        if end > start
    ]
    return merge_and_bound_segments(
        raw_turns,
        min_duration=min_duration,
        max_duration=max_duration,
        merge_gap=merge_gap,
    )


def estimate_snr_db(audio: np.ndarray, sr: int, frame_ms: float = 25.0) -> float:
    """Estimate speech-to-floor SNR in dB using frame RMS percentiles (p90 / p10)."""
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    if mono.size < frame_len:
        return 0.0
    n_frames = mono.size // frame_len
    frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p90 = float(np.percentile(rms, 90))
    p10 = float(np.percentile(rms, 10))
    return float(20.0 * math.log10((p90 + 1e-8) / (p10 + 1e-8)))


def _get_pyannote_pipeline(
    hf_token: Optional[str],
    device: Optional[str],
    model_id: str = DEFAULT_PYANNOTE_MODEL,
) -> Any:
    try:
        from pyannote.audio import Pipeline
        import torch
    except ImportError as exc:
        raise ImportError(
            "pyannote.audio>=4.0 is required for --segmenter pyannote. "
            "Run with: uv run --with 'pyannote.audio>=4.0' --with qwen-asr python tools/build_movie_dataset.py ..."
        ) from exc

    resolved_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    token = hf_token or os.environ.get("HF_TOKEN")
    cache_key = (model_id, resolved_dev, token or "")
    if cache_key not in _PYANNOTE_PIPELINE_CACHE:
        params = inspect.signature(Pipeline.from_pretrained).parameters
        if "token" in params:
            pipeline = Pipeline.from_pretrained(model_id, token=token)
        else:
            pipeline = Pipeline.from_pretrained(model_id, use_auth_token=token)
        pipeline.to(torch.device(resolved_dev))
        _PYANNOTE_PIPELINE_CACHE[cache_key] = pipeline
    return _PYANNOTE_PIPELINE_CACHE[cache_key]


def diarize_audio_pyannote(
    audio_path: Path,
    hf_token: Optional[str] = None,
    device: Optional[str] = None,
    overlap_pad: float = 0.05,
    min_duration: float = 1.5,
    max_duration: float = 14.0,
    merge_gap: float = 0.4,
    model_id: str = DEFAULT_PYANNOTE_MODEL,
    audio: Optional[np.ndarray] = None,
    sr: Optional[int] = None,
    pipeline: Optional[Any] = None,
) -> List[Tuple[float, float, str]]:
    """Run pyannote diarization, drop overlapping speech, and return clean turns."""
    if pipeline is None:
        pipeline = _get_pyannote_pipeline(hf_token=hf_token, device=device, model_id=model_id)

    if audio is not None and sr is not None:
        import torch

        mono = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
        waveform = torch.from_numpy(mono).unsqueeze(0)
        diarization = pipeline({"waveform": waveform, "sample_rate": int(sr)})
    else:
        diarization = pipeline(str(audio_path))

    # Keep speaker_diarization (not exclusive_speaker_diarization) so overlaps are dropped cleanly.
    annotation = getattr(diarization, "speaker_diarization", diarization)
    turns = [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    clean = remove_overlapping_intervals(turns, overlap_pad=overlap_pad)
    return merge_and_bound_segments(
        clean,
        min_duration=min_duration,
        max_duration=max_duration,
        merge_gap=merge_gap,
    )


class QwenKhmerTranscriber:
    """Batch Khmer transcriber backed by seanghay/Qwen3-ASR-0.6B-Khmer."""

    def __init__(
        self,
        model_id: str = "seanghay/Qwen3-ASR-0.6B-Khmer",
        device: Optional[str] = None,
        batch_size: int = 16,
        max_new_tokens: int = 256,
    ):
        try:
            from qwen_asr import Qwen3ASRModel
            import torch
        except ImportError as exc:
            raise ImportError(
                "qwen-asr is required for transcription. "
                "Run with: uv run --with pyannote.audio --with qwen-asr python tools/build_movie_dataset.py ..."
            ) from exc

        resolved_dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if resolved_dev.startswith("cuda") else torch.float32
        self.model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=resolved_dev,
            max_inference_batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )

    def transcribe_batch(self, wav_paths: Sequence[Path]) -> List[str]:
        """Transcribe a batch of WAV paths and return raw transcript strings."""
        if not wav_paths:
            return []
        results = self.model.transcribe(audio=[str(p) for p in wav_paths])
        return [str(getattr(item, "text", item) or "") for item in results]


def _write_metadata_tsv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    lines = ["audio_path\tspeaker\tduration\ttext"]
    for row in rows:
        text = str(row.get("text") or "").replace("\t", " ").replace("\n", " ")
        lines.append(f"{row['audio_path']}\t{row['speaker']}\t{row['duration']}\t{text}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_resume_state(
    output_dir: Path,
) -> Tuple[Set[str], List[Dict[str, Any]], Set[str]]:
    proc_path = output_dir / "processed_files.json"
    kept_path = output_dir / "kept_rows.jsonl"
    processed: Set[str] = set()
    kept: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    if proc_path.exists():
        processed = set(json.loads(proc_path.read_text(encoding="utf-8")))
    if kept_path.exists():
        for line in kept_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            kept.append(row)
            seen_ids.add(str(row["id"]))
    return processed, kept, seen_ids


def _save_resume_state(
    output_dir: Path,
    processed: Set[str],
    kept: Sequence[Dict[str, Any]],
) -> None:
    (output_dir / "processed_files.json").write_text(
        json.dumps(sorted(processed), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with open(output_dir / "kept_rows.jsonl", "w", encoding="utf-8") as fout:
        for row in kept:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_movie_dataset(
    input_dir: Path,
    output_dir: Path,
    segmenter: str = "pyannote",
    pyannote_model: str = DEFAULT_PYANNOTE_MODEL,
    transcriber: Optional[Callable[[Sequence[Path]], Sequence[str]]] = None,
    asr_model: str = "seanghay/Qwen3-ASR-0.6B-Khmer",
    asr_batch_size: int = 16,
    device: Optional[str] = None,
    hf_token: Optional[str] = None,
    sample_rate: int = 22050,
    min_duration: float = 1.5,
    max_duration: float = 14.0,
    merge_gap: float = 0.4,
    overlap_pad: float = 0.05,
    min_snr_db: Optional[float] = None,
    max_clip_ratio: Optional[float] = 0.01,
    min_cps: Optional[float] = 3.0,
    max_cps: Optional[float] = 30.0,
    collapse_khmer_spaces: bool = True,
    val_ratio: float = 0.05,
    val_by_speaker: bool = True,
    resume: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Segment vocal tracks, run Khmer ASR, filter quality, and write TTS manifests."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    audio_files = discover_audio_files(Path(input_dir))
    if not audio_files:
        raise FileNotFoundError(f"No audio files found under {input_dir}")

    processed: Set[str] = set()
    kept: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    if resume:
        processed, kept, seen_ids = _load_resume_state(output_dir)

    if transcriber is None:
        asr = QwenKhmerTranscriber(
            model_id=asr_model,
            device=device,
            batch_size=asr_batch_size,
        )
        transcriber_fn: Callable[[Sequence[Path]], Sequence[str]] = asr.transcribe_batch
    else:
        transcriber_fn = transcriber

    text_normalizer = TextNormalizer()
    skipped: Counter[str] = Counter()

    for src_path in tqdm(audio_files, desc="Processing vocal tracks"):
        file_key = src_path.resolve().as_posix()
        if resume and file_key in processed:
            continue

        file_stem = _SAFE_ID_RE.sub("_", src_path.stem).strip("_") or "movie"
        audio, sr = librosa.load(str(src_path), sr=None, mono=True)

        if segmenter == "pyannote":
            turns = diarize_audio_pyannote(
                src_path,
                hf_token=hf_token,
                device=device,
                overlap_pad=overlap_pad,
                min_duration=min_duration,
                max_duration=max_duration,
                merge_gap=merge_gap,
                model_id=pyannote_model,
                audio=audio,
                sr=int(sr),
            )
        elif segmenter == "vad":
            turns = segment_audio_vad(
                audio,
                sr=int(sr),
                min_duration=min_duration,
                max_duration=max_duration,
                merge_gap=merge_gap,
            )
        else:
            raise ValueError(f"Unsupported segmenter: {segmenter}")

        candidates: List[Dict[str, Any]] = []
        for idx, (seg_s, seg_e, raw_spk) in enumerate(turns):
            s_idx = max(0, int(round(seg_s * sr)))
            e_idx = min(len(audio), int(round(seg_e * sr)))
            chunk = audio[s_idx:e_idx]
            if min_snr_db is not None and estimate_snr_db(chunk, int(sr)) < min_snr_db:
                skipped["low_snr"] += 1
                continue

            processed_wav, duration, reason = process_audio_array(
                chunk,
                orig_sr=int(sr),
                target_sr=sample_rate,
                min_duration=min_duration,
                max_duration=max_duration,
                max_clip_ratio=max_clip_ratio,
            )
            if reason is not None or processed_wav is None:
                skipped[reason or "audio_error"] += 1
                continue

            utt_id = f"{file_stem}_{idx:05d}"
            while utt_id in seen_ids:
                idx += 1
                utt_id = f"{file_stem}_{idx:05d}"
            seen_ids.add(utt_id)

            wav_rel = Path("wavs") / f"movie_{utt_id}.wav"
            wav_abs = output_dir / wav_rel
            save_mono_pcm16_wav(wav_abs, processed_wav, sample_rate)
            speaker_id = f"{file_stem}_{_SAFE_ID_RE.sub('_', raw_spk)}"
            candidates.append(
                {
                    "id": utt_id,
                    "wav_rel": wav_rel,
                    "wav_abs": wav_abs,
                    "duration": duration,
                    "speaker": speaker_id,
                }
            )

        for start in range(0, len(candidates), max(1, asr_batch_size)):
            batch_cands = candidates[start : start + max(1, asr_batch_size)]
            transcripts = list(transcriber_fn([c["wav_abs"] for c in batch_cands]))
            for cand, raw_text in zip(batch_cands, transcripts):
                raw_text = str(raw_text or "").strip()
                if not raw_text or not has_khmer_text(raw_text):
                    skipped["no_khmer"] += 1
                    cand["wav_abs"].unlink(missing_ok=True)
                    continue

                cleaned_text = clean_khmer_transcript(
                    raw_text,
                    text_normalizer=text_normalizer,
                    collapse_khmer_spaces=collapse_khmer_spaces,
                )
                if not cleaned_text or not has_khmer_text(cleaned_text):
                    skipped["empty_text"] += 1
                    cand["wav_abs"].unlink(missing_ok=True)
                    continue

                cps = len(cleaned_text.replace(" ", "")) / max(float(cand["duration"]), 1e-6)
                if min_cps is not None and cps < min_cps:
                    skipped["cps_too_low"] += 1
                    cand["wav_abs"].unlink(missing_ok=True)
                    continue
                if max_cps is not None and cps > max_cps:
                    skipped["cps_too_high"] += 1
                    cand["wav_abs"].unlink(missing_ok=True)
                    continue

                kept.append(
                    {
                        "id": cand["id"],
                        "audio_path": cand["wav_rel"].as_posix(),
                        "text": cleaned_text,
                        "raw_text": raw_text,
                        "duration": cand["duration"],
                        "sample_rate": sample_rate,
                        "speaker": cand["speaker"],
                        "source": "movie",
                        "lang": "km",
                    }
                )

        processed.add(file_key)
        _save_resume_state(output_dir, processed, kept)

    _write_metadata_tsv(output_dir / "metadata.tsv", kept)
    return _split_and_write_manifests(
        kept,
        output_dir=output_dir,
        val_ratio=val_ratio,
        seed=seed,
        val_by_speaker=val_by_speaker,
        extra_summary={
            "source_files": len(audio_files),
            "sample_rate": sample_rate,
            "pyannote_model": pyannote_model if segmenter == "pyannote" else None,
            "skipped": dict(sorted(skipped.items())),
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment movie vocal tracks, transcribe Khmer ASR, and build an IndexTTS-2.5 dataset."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder or file of vocal WAVs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/movie_km_ds"),
        help="Destination folder for wavs/, train.jsonl, val.jsonl, metadata.tsv.",
    )
    parser.add_argument(
        "--segmenter",
        choices=["pyannote", "vad"],
        default="pyannote",
        help="Speaker diarization + overlap filter ('pyannote') or energy VAD ('vad').",
    )
    parser.add_argument(
        "--pyannote-model",
        default=DEFAULT_PYANNOTE_MODEL,
        help="HuggingFace pyannote diarization pipeline model ID.",
    )
    parser.add_argument("--asr-model", default="seanghay/Qwen3-ASR-0.6B-Khmer")
    parser.add_argument("--asr-batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--hf-token", type=str, default=None)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--min-duration", type=float, default=1.5)
    parser.add_argument("--max-duration", type=float, default=14.0)
    parser.add_argument("--merge-gap", type=float, default=0.4)
    parser.add_argument("--overlap-pad", type=float, default=0.05)
    parser.add_argument("--min-snr-db", type=float, default=None)
    parser.add_argument("--max-clip-ratio", type=float, default=0.01)
    parser.add_argument("--min-cps", type=float, default=3.0)
    parser.add_argument("--max-cps", type=float, default=30.0)
    parser.add_argument("--collapse-khmer-spaces", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--val-by-speaker", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    summary = build_movie_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        segmenter=args.segmenter,
        pyannote_model=args.pyannote_model,
        asr_model=args.asr_model,
        asr_batch_size=args.asr_batch_size,
        device=args.device,
        hf_token=args.hf_token,
        sample_rate=args.sample_rate,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        merge_gap=args.merge_gap,
        overlap_pad=args.overlap_pad,
        min_snr_db=args.min_snr_db,
        max_clip_ratio=args.max_clip_ratio,
        min_cps=args.min_cps,
        max_cps=args.max_cps,
        collapse_khmer_spaces=args.collapse_khmer_spaces,
        val_ratio=args.val_ratio,
        val_by_speaker=args.val_by_speaker,
        resume=args.resume,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
