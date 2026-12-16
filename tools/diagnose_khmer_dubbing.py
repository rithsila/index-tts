#!/usr/bin/env python3
"""Phase 0 Mac diagnostic gates for GhostDub Khmer IndexTTS-2.5 dubbing.

Runs two free local listening gates on macOS (CPU/MPS, one model at a time):
  Gate 1: American-accent leak isolation (A/B/C/D ref vs emo matrix on GhostDub cues)
  Gate 2: Dub Script space/pause A/B test (strip vs comma vs clause-split + silence)

Helper functions stay stdlib + numpy only so non-GPU unit tests import quickly.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import wave

import numpy as np

from indextts.utils.km_tn import collapse_khmer_word_spaces

_KHMER_CLAUSE_SPACE_RE = re.compile(r"(?<=[\u1780-\u17ff])\s+(?=[\u1780-\u17ff])")
_KHMER_CHAR_RE = re.compile(r"[\u1780-\u17ff]")

DEFAULT_KM_REF = "/Users/rithsila/Downloads/News today.wav"
DEFAULT_DECLAN_REF = "/Users/rithsila/Projects/ghostdub/cache/character_refs/spk_09_66f2f37e5d25.wav"
DEFAULT_HARPER_REF = (
    "/Users/rithsila/Projects/ghostdub/cache/character_refs/"
    "spk_03__online_b806bde49303935e2_bf69c681c634.wav"
)

GATE1_CUES: List[Dict[str, str]] = [
    {
        "id": "cue_0001",
        "actor": "Declan",
        "actor_ref": DEFAULT_DECLAN_REF,
        "text": "ផ្ទះក៏គ្មាន ឡានក៏គ្មាន ការងារក៏មិនទៀងទាត់។",
        "en": "No house, no car, no steady job.",
    },
    {
        "id": "cue_0003",
        "actor": "Harper",
        "actor_ref": DEFAULT_HARPER_REF,
        "text": "បាត់បង់ការងារ មិនមែនថាបងបរាជ័យទេ។",
        "en": "Losing a job doesn't make you a failure.",
    },
]

GATE2_CUES: List[Dict[str, str]] = [
    {
        "id": "cue_0001",
        "text": "ផ្ទះក៏គ្មាន ឡានក៏គ្មាន ការងារក៏មិនទៀងទាត់។",
        "en": "No house, no car, no steady job.",
    },
    {
        "id": "cue_0003",
        "text": "បាត់បង់ការងារ មិនមែនថាបងបរាជ័យទេ។",
        "en": "Losing a job doesn't make you a failure.",
    },
    {
        "id": "margaret",
        "text": "ខ្ញុំភ្លេចយកលុយមក អ្នកបើកឡានខ្ញុំកំពុងមកហើយ។",
        "en": "I forgot my money. My driver's on his way.",
    },
]


def replace_khmer_spaces_with_comma(text: str) -> str:
    """Convert Khmer inter-clause spaces into ', ' while normalizing extra whitespace."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text.strip())
    return _KHMER_CLAUSE_SPACE_RE.sub(", ", cleaned)


def split_khmer_clauses(text: str) -> List[str]:
    """Split a Khmer dubbing line at inter-Khmer spaces and collapse intra-clause spaces."""
    if not text or not text.strip():
        return []
    raw_parts = _KHMER_CLAUSE_SPACE_RE.split(text.strip())
    clauses: List[str] = []
    for part in raw_parts:
        collapsed = collapse_khmer_word_spaces(part.strip()).strip()
        if collapsed:
            clauses.append(collapsed)
    return clauses


def _read_pcm16_wav(path: Path) -> Tuple[np.ndarray, int]:
    """Read a WAV file as mono float32 samples in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        width = wf.getsampwidth()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {path}, got sample width {width}")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono float32 samples in [-1, 1] as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = np.clip(clipped * 32767.0, -32768, 32767).astype("<i2")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    tmp_path.replace(path)


def _apply_edge_fades(samples: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply smooth raised-cosine fade-in and fade-out at clip boundaries."""
    out = np.array(samples, dtype=np.float32, copy=True)
    n = min(int(fade_samples), out.shape[0] // 2)
    if n <= 1:
        return out
    ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32)))
    out[:n] *= ramp_in
    out[-n:] *= ramp_in[::-1]
    return out


def concat_wavs_with_silence(
    wav_paths: Sequence[Path],
    out_path: Path,
    pause_ms: int = 180,
    fade_ms: int = 10,
) -> None:
    """Concatenate 16-bit PCM WAV files with raised-cosine fades and fixed silence gaps."""
    if not wav_paths:
        raise ValueError("wav_paths must not be empty")
    expected_sr: Optional[int] = None
    chunks: List[np.ndarray] = []
    silence: Optional[np.ndarray] = None

    for idx, wav_path in enumerate(wav_paths):
        samples, sr = _read_pcm16_wav(Path(wav_path))
        if expected_sr is None:
            expected_sr = sr
            gap_len = max(0, int(round(sr * pause_ms / 1000.0)))
            silence = np.zeros(gap_len, dtype=np.float32)
        elif sr != expected_sr:
            raise ValueError(f"Sample rate mismatch: expected {expected_sr}, got {sr} at {wav_path}")

        fade_samples = max(0, int(round(sr * fade_ms / 1000.0)))
        chunks.append(_apply_edge_fades(samples, fade_samples))
        if idx < len(wav_paths) - 1 and silence is not None and silence.size > 0:
            chunks.append(silence)

    merged = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
    _write_pcm16_wav(Path(out_path), merged, expected_sr or 22050)


def measure_wav_metrics(path: Path, text: str) -> Dict[str, Any]:
    """Compute audio health, speaking rate, and longest internal pause in ms."""
    samples, sr = _read_pcm16_wav(Path(path))
    n = int(samples.shape[0])
    audio_sec = n / float(sr) if sr > 0 else 0.0
    finite = bool(np.isfinite(samples).all())
    rms = float(np.sqrt(np.mean(np.square(samples)))) if n > 0 else 0.0
    rms_dbfs = 20.0 * math.log10(rms) if rms > 0 else -120.0
    clip_ratio = float(np.mean(np.abs(samples) >= 0.999)) if n > 0 else 0.0

    khmer_chars = len(_KHMER_CHAR_RE.findall(text or ""))
    khmer_cps = round(khmer_chars / audio_sec, 2) if audio_sec > 0 else 0.0

    max_internal_pause_ms = _measure_max_internal_pause_ms(samples, sr)
    return {
        "sample_rate": sr,
        "audio_sec": round(audio_sec, 3),
        "khmer_chars": khmer_chars,
        "khmer_chars_per_sec": khmer_cps,
        "rms_dbfs": round(rms_dbfs, 2),
        "clip_ratio": round(clip_ratio, 5),
        "finite": finite,
        "max_internal_pause_ms": round(max_internal_pause_ms, 1),
    }


def _measure_max_internal_pause_ms(
    samples: np.ndarray,
    sr: int,
    frame_ms: int = 20,
    hop_ms: int = 10,
    drop_db: float = 30.0,
) -> float:
    """Measure the longest internal quiet span strictly between first and last speech frames."""
    if sr <= 0 or samples.size == 0:
        return 0.0
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if samples.shape[0] < frame_len:
        return 0.0

    starts = range(0, samples.shape[0] - frame_len + 1, hop_len)
    frame_dbs = []
    for s in starts:
        win = samples[s : s + frame_len]
        r = float(np.sqrt(np.mean(np.square(win))))
        frame_dbs.append(20.0 * math.log10(r + 1e-12))

    if not frame_dbs:
        return 0.0
    dbs = np.asarray(frame_dbs, dtype=np.float32)
    peak_db = float(np.max(dbs))
    if peak_db <= -80.0:
        return 0.0

    active = dbs >= (peak_db - drop_db)
    active_idx = np.flatnonzero(active)
    if active_idx.size < 2:
        return 0.0

    first_act = int(active_idx[0])
    last_act = int(active_idx[-1])
    max_run = 0
    cur_run = 0
    for is_act in active[first_act : last_act + 1]:
        if not is_act:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return float(max_run * hop_ms)


def _check_refs_exist(paths: Sequence[str]) -> None:
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing reference audio file(s): {missing}")


def _write_listening_sheet(
    out_dir: Path,
    gate1_rows: Sequence[Dict[str, Any]],
    gate2_rows: Sequence[Dict[str, Any]],
    pause_ms: int,
) -> Path:
    sheet_path = out_dir / "listening_sheet.md"
    lines: List[str] = [
        "# Khmer Dubbing Phase 0 Listening Sheet (v3 Baseline)",
        "",
        "Open this file in VS Code / Cursor so Khmer script renders cleanly.",
        "",
        "## Gate 1: American Accent Leak Test (A / B / C / D)",
        "",
        "Same GhostDub cues (`cue_0001` Declan, `cue_0003` Harper), greedy decoding, no spaces:",
        "- **A**: English actor ref for timbre + emotion (current GhostDub)",
        "- **B**: English actor ref for timbre + Khmer `News today.wav` for emotion (`emo_alpha=1.0`)",
        "- **C**: Khmer `News today.wav` for timbre + English actor ref for emotion (`emo_alpha=0.75`)",
        "- **D**: Khmer `News today.wav` for timbre + emotion (native ceiling)",
        "",
        "| file | cue | actor | ref_timbre | ref_emo | sec | chars/s | text (EN) |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for row in gate1_rows:
        lines.append(
            f"| `{row['file']}` | `{row['cue_id']}` | {row['actor']} | {row['timbre']} | {row['emo']} | "
            f"{row['audio_sec']} | {row['khmer_chars_per_sec']} | {row['text']} ({row['en']}) |"
        )

    lines.extend(["", "Play Gate 1 in terminal (Declan then Harper):", "", "```bash"])
    for cue in GATE1_CUES:
        cmds = " ; ".join(
            f"afplay {out_dir / r['file']}" for r in gate1_rows if r["cue_id"] == cue["id"]
        )
        lines.append(cmds)
    lines.extend(
        [
            "```",
            "",
            "**How to read Gate 1:**",
            "1. If **B** sounds much more native Khmer than **A** -> English `emo_vec` (W2V-BERT) causes the American accent.",
            "2. If **C** sounds native Khmer with actor emotion, while **A** and **B** sound American -> English `campplus` / `s2mel` prompt causes the accent.",
            "3. If **A/B** have strong American accent AND **C** loses actor voice -> cross-utterance + accent-invariant v4 GPT training is required.",
            "",
            "---",
            "",
            "## Gate 2: Dub Script Pause Test (P0 vs P1 vs P2)",
            "",
            f"All clips use Khmer `News today.wav` ref and greedy decoding (`P2` inserts {pause_ms} ms silence).",
            "",
            "| file | cue | mode | sec | chars/s | max_pause_ms | sent text |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in gate2_rows:
        lines.append(
            f"| `{row['file']}` | `{row['cue_id']}` | `{row['mode']}` | {row['audio_sec']} | "
            f"{row['khmer_chars_per_sec']} | {row['max_internal_pause_ms']} | `{row['sent_text']}` |"
        )

    lines.extend(["", "Play Gate 2 in terminal (P0 strip -> P1 comma -> P2 split silence):", "", "```bash"])
    for cue in GATE2_CUES:
        cmds = " ; ".join(
            f"afplay {out_dir / r['file']}" for r in gate2_rows if r["cue_id"] == cue["id"]
        )
        lines.append(cmds)
    lines.extend(
        [
            "```",
            "",
            "**How to read Gate 2:**",
            "- Compare `P0_strip` (0 ms space) vs `P1_comma` (`, ` in text) vs `P2_split_sil` (split + silence).",
            "- Target pause is **120–280 ms** so multi-clause sentences keep clear meaning.",
            "",
        ]
    )
    sheet_path.write_text("\n".join(lines), encoding="utf-8")
    return sheet_path


def run_diagnostics(
    cfg_path: str,
    model_dir: str,
    gpt_checkpoint: Optional[str],
    km_ref: str,
    out_dir: Path,
    pause_ms: int = 180,
) -> Dict[str, Any]:
    """Generate Gate 1 and Gate 2 WAVs on local Mac hardware and write reports."""
    ref_paths = [km_ref] + [c["actor_ref"] for c in GATE1_CUES]
    _check_refs_exist(ref_paths)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lazy import keeps non-GPU tests fast and avoids loading ML weights on import.
    from indextts.infer_v2_5 import IndexTTS2

    tts = IndexTTS2(
        cfg_path=cfg_path,
        model_dir=model_dir,
        use_bf16=False,
        use_cuda_kernel=False,
        use_deepspeed=False,
        use_qwen_emo=False,
        gpt_checkpoint=gpt_checkpoint,
    )

    gate1_rows: List[Dict[str, Any]] = []
    for cue in GATE1_CUES:
        text_clean = collapse_khmer_word_spaces(cue["text"])
        combos = [
            ("A", "en_ref_en_emo", cue["actor_ref"], None, 1.0, cue["actor"], cue["actor"]),
            ("B", "en_ref_km_emo", cue["actor_ref"], km_ref, 1.0, cue["actor"], "Khmer_News"),
            ("C", "km_ref_en_emo", km_ref, cue["actor_ref"], 0.75, "Khmer_News", cue["actor"]),
            ("D", "km_ref_km_emo", km_ref, None, 1.0, "Khmer_News", "Khmer_News"),
        ]
        for letter, label, spk_ref, emo_ref, emo_alpha, timbre_lbl, emo_lbl in combos:
            fname = f"gate1_{cue['id']}_{letter}_{label}.wav"
            out_wav = out_dir / fname
            tts.infer(
                spk_audio_prompt=spk_ref,
                text=text_clean,
                output_path=str(out_wav),
                lang="km",
                emo_audio_prompt=emo_ref,
                emo_alpha=emo_alpha,
                do_sample=False,
                num_beams=1,
            )
            metrics = measure_wav_metrics(out_wav, text_clean)
            gate1_rows.append(
                {
                    "file": fname,
                    "cue_id": cue["id"],
                    "actor": cue["actor"],
                    "combo": letter,
                    "label": label,
                    "timbre": timbre_lbl,
                    "emo": emo_lbl,
                    "text": cue["text"],
                    "en": cue["en"],
                    "sent_text": text_clean,
                    **metrics,
                }
            )

    gate2_rows: List[Dict[str, Any]] = []
    for cue in GATE2_CUES:
        # P0: strip spaces (current server behavior)
        t_strip = collapse_khmer_word_spaces(cue["text"])
        f_p0 = f"gate2_{cue['id']}_P0_strip.wav"
        tts.infer(
            spk_audio_prompt=km_ref,
            text=t_strip,
            output_path=str(out_dir / f_p0),
            lang="km",
            do_sample=False,
            num_beams=1,
        )
        gate2_rows.append(
            {
                "file": f_p0,
                "cue_id": cue["id"],
                "mode": "P0_strip",
                "sent_text": t_strip,
                **measure_wav_metrics(out_dir / f_p0, cue["text"]),
            }
        )

        # P1: map Khmer phrase spaces -> ', '
        t_comma = replace_khmer_spaces_with_comma(cue["text"])
        f_p1 = f"gate2_{cue['id']}_P1_comma.wav"
        tts.infer(
            spk_audio_prompt=km_ref,
            text=t_comma,
            output_path=str(out_dir / f_p1),
            lang="km",
            do_sample=False,
            num_beams=1,
        )
        gate2_rows.append(
            {
                "file": f_p1,
                "cue_id": cue["id"],
                "mode": "P1_comma",
                "sent_text": t_comma,
                **measure_wav_metrics(out_dir / f_p1, cue["text"]),
            }
        )

        # P2: synthesize each clause and join with fixed silence
        clauses = split_khmer_clauses(cue["text"])
        f_p2 = f"gate2_{cue['id']}_P2_split_sil.wav"
        with tempfile.TemporaryDirectory(prefix="km_diag_clauses_") as tmp_dir:
            clause_wavs: List[Path] = []
            for idx, clause in enumerate(clauses):
                cw = Path(tmp_dir) / f"clause_{idx}.wav"
                tts.infer(
                    spk_audio_prompt=km_ref,
                    text=clause,
                    output_path=str(cw),
                    lang="km",
                    do_sample=False,
                    num_beams=1,
                )
                clause_wavs.append(cw)
            concat_wavs_with_silence(clause_wavs, out_dir / f_p2, pause_ms=pause_ms, fade_ms=10)
        gate2_rows.append(
            {
                "file": f_p2,
                "cue_id": cue["id"],
                "mode": "P2_split_sil",
                "sent_text": " | ".join(clauses),
                **measure_wav_metrics(out_dir / f_p2, cue["text"]),
            }
        )

    results = {
        "cfg_path": cfg_path,
        "gpt_checkpoint": gpt_checkpoint,
        "km_ref": km_ref,
        "pause_ms": pause_ms,
        "gate1": gate1_rows,
        "gate2": gate2_rows,
    }
    (out_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_listening_sheet(out_dir, gate1_rows, gate2_rows, pause_ms=pause_ms)
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 0 Khmer GhostDub diagnostics.")
    parser.add_argument("--cfg-path", default="checkpoints_25/config_khmer_v3.yaml")
    parser.add_argument("--model-dir", default="checkpoints_25")
    parser.add_argument("--gpt-checkpoint", default="checkpoints_25/khmer_v3/gpt.pth")
    parser.add_argument("--km-ref", default=DEFAULT_KM_REF)
    parser.add_argument("--out-dir", default="outputs/dubbing_diag")
    parser.add_argument("--pause-ms", type=int, default=180)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    results = run_diagnostics(
        cfg_path=args.cfg_path,
        model_dir=args.model_dir,
        gpt_checkpoint=args.gpt_checkpoint,
        km_ref=args.km_ref,
        out_dir=Path(args.out_dir),
        pause_ms=args.pause_ms,
    )
    print(
        f"Done: {len(results['gate1'])} Gate 1 WAVs + {len(results['gate2'])} Gate 2 WAVs "
        f"saved in {args.out_dir}"
    )


if __name__ == "__main__":
    main()
