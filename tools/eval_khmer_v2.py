#!/usr/bin/env python3
"""Local pass/fail evaluation for the Khmer v2 GPT checkpoint.

Stages:
  verify    T0 file integrity + T1 checkpoint health (finite tensors, same keys as base).
  generate  T2 Khmer smoke + T3 zh/en regression + T5 edge cases, for each model.
            Writes WAVs, report.json, summary.md and a listening sheet (T4, human).

Torch / IndexTTS are imported lazily so the metric helpers stay stdlib + numpy only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Known values of the v2 checkpoint uploaded to rithsila/indextts-2.5-khmer.
V2_EXPECTED_BYTES = 3259542069
V2_EXPECTED_SHA256 = "7326c2f4923aea17368e4955643fc4e3b9732e9e96e543f0755be304a0a0c4d0"
V2_EXPECTED_TENSORS = 456

# (case_id, lang, group, text)
TEST_CASES: List[Tuple[str, str, str, str]] = [
    ("km01", "km", "smoke", "សួស្តី! តើអ្នកសុខសប្បាយជាទេ?"),
    ("km02", "km", "smoke", "ថ្ងៃនេះអាកាសធាតុល្អណាស់ ខ្ញុំចង់ទៅលេងសមុទ្រ។"),
    ("km03", "km", "smoke", "ខ្ញុំឈ្មោះសុខា ខ្ញុំរស់នៅក្នុងទីក្រុងភ្នំពេញ។"),
    ("km04", "km", "smoke", "សូមអរគុណច្រើនសម្រាប់ជំនួយរបស់អ្នក។"),
    ("km05", "km", "smoke", "បាទ ខ្ញុំយល់ហើយ។"),
    ("km06", "km", "smoke", "ហេតុអ្វីបានជាអ្នកមកយឺតម្លេះ?"),
    (
        "km07",
        "km",
        "smoke",
        "ប្រទេសកម្ពុជាមានប្រវត្តិសាស្ត្រយូរលង់ណាស់។ ប្រាសាទអង្គរវត្តគឺជានិមិត្តរូបរបស់ជាតិខ្មែរ "
        "ហើយភ្ញៀវទេសចរជាច្រើនមកទស្សនាជារៀងរាល់ឆ្នាំ។ យើងគួរតែថែរក្សាបេតិកភណ្ឌនេះសម្រាប់កូនចៅជំនាន់ក្រោយ។",
    ),
    ("km08", "km", "edge", "តម្លៃគឺ ២៥០០ រៀល នៅថ្ងៃទី ១៥ ខែមករា ឆ្នាំ ២០២៦។"),
    ("km09", "km", "edge", "យើងទិញផ្លែឈើ បន្លែ សាច់ ។ល។"),
    ("km10", "km", "edge", "ខ្ញុំប្រើ IndexTTS ដើម្បីបង្កើតសំឡេងនៅម៉ោង 08:30។"),
    ("zh01", "zh", "regression", "你好，今天天气很好，我们一起去公园散步吧。"),
    ("zh02", "zh", "regression", "这是一个语音合成测试，请仔细听每一个字。"),
    ("en01", "en", "regression", "Hello, this is a short English test after Khmer fine-tuning."),
    ("en02", "en", "regression", "The quick brown fox jumps over the lazy dog."),
]

# Seconds of audio per text character (loose bounds: catch runaway or truncated output).
SEC_PER_CHAR: Dict[str, Tuple[float, float]] = {
    "km": (0.03, 0.20),
    "zh": (0.10, 0.60),
    "en": (0.03, 0.20),
}
MIN_RMS_DBFS = -40.0  # quieter than this = near silence
MAX_CLIP_RATIO = 0.005  # more than 0.5% samples at full scale = clipping


# ---------------------------------------------------------------- helpers

def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_wav_float(path: Path):
    """Return (samples as float32 in [-1, 1], sample_rate). Supports 16-bit PCM."""
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        width = wf.getsampwidth()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM, got sample width {width}")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def audio_metrics(path: Path) -> Dict[str, float]:
    import numpy as np

    data, rate = read_wav_float(path)
    n = int(data.shape[0])
    duration = n / float(rate) if rate else 0.0
    finite = bool(np.isfinite(data).all())
    rms = float(np.sqrt(np.mean(np.square(data)))) if n else 0.0
    rms_dbfs = 20.0 * math.log10(rms) if rms > 0 else -120.0
    clip_ratio = float(np.mean(np.abs(data) >= 0.999)) if n else 0.0
    return {
        "sample_rate": rate,
        "audio_sec": round(duration, 3),
        "finite": finite,
        "rms_dbfs": round(rms_dbfs, 2),
        "clip_ratio": round(clip_ratio, 5),
    }


def check_audio(metrics: Dict[str, float], lang: str, text: str) -> List[str]:
    """Return a list of failure reasons (empty list = PASS)."""
    reasons: List[str] = []
    if not metrics.get("finite", False):
        reasons.append("non_finite_samples")
    if metrics.get("rms_dbfs", -120.0) < MIN_RMS_DBFS:
        reasons.append(f"near_silence ({metrics.get('rms_dbfs')} dBFS)")
    if metrics.get("clip_ratio", 0.0) > MAX_CLIP_RATIO:
        reasons.append(f"clipping ({metrics.get('clip_ratio')})")
    n_chars = len(text.replace(" ", ""))
    lo, hi = SEC_PER_CHAR.get(lang, (0.03, 0.60))
    sec = float(metrics.get("audio_sec", 0.0))
    if sec < lo * n_chars:
        reasons.append(f"too_short ({sec:.2f}s < {lo * n_chars:.2f}s)")
    if sec > hi * n_chars:
        reasons.append(f"too_long ({sec:.2f}s > {hi * n_chars:.2f}s)")
    return reasons


def parse_models(arg: str) -> List[Tuple[str, Path, Optional[Path]]]:
    """Parse ``name=ckpt[@cfg]`` comma-separated model specs."""
    out: List[Tuple[str, Path, Optional[Path]]] = []
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"model spec must be name=path[@cfg], got: {item}")
        name, spec = item.split("=", 1)
        name, spec = name.strip(), spec.strip()
        if not name or not spec:
            raise ValueError(f"model spec must be name=path[@cfg], got: {item}")
        if "@" in spec:
            ckpt_str, cfg_str = spec.rsplit("@", 1)
            ckpt_str, cfg_str = ckpt_str.strip(), cfg_str.strip()
            if not ckpt_str or not cfg_str:
                raise ValueError(f"model spec must be name=path[@cfg], got: {item}")
            cfg: Optional[Path] = Path(cfg_str)
        else:
            ckpt_str, cfg = spec, None
        out.append((name, Path(ckpt_str), cfg))
    if not out:
        raise ValueError("no models given")
    return out


def _state_dict(obj):
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    return obj


# ---------------------------------------------------------------- stage: verify

def stage_verify(ckpt: Path, base: Optional[Path]) -> Dict[str, object]:
    import torch

    res: Dict[str, object] = {"checkpoint": str(ckpt)}
    if not ckpt.is_file():
        res["T0"] = {"pass": False, "reason": "file_missing"}
        res["T1"] = {"pass": False, "reason": "file_missing"}
        return res

    size = ckpt.stat().st_size
    sha = sha256_file(ckpt)
    res["T0"] = {
        "pass": size == V2_EXPECTED_BYTES and sha == V2_EXPECTED_SHA256,
        "bytes": size,
        "sha256": sha,
    }

    obj = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    sd = _state_dict(obj)
    tensors = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    non_finite = [k for k, v in tensors.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    raw_meta = obj.get("meta") if isinstance(obj, dict) and isinstance(obj.get("meta"), dict) else obj
    meta = {k: raw_meta.get(k) for k in ("epoch", "global_step", "val_loss", "val_by_lang")} if isinstance(raw_meta, dict) else {}
    t1: Dict[str, object] = {
        "tensors": len(tensors),
        "non_finite": non_finite[:10],
        "meta": meta,
    }
    ok = len(tensors) == V2_EXPECTED_TENSORS and not non_finite
    if base is not None and base.is_file():
        bsd = _state_dict(torch.load(str(base), map_location="cpu", weights_only=False))
        missing = sorted(set(bsd) - set(sd))
        extra = sorted(set(sd) - set(bsd))
        shape_bad = [k for k in set(sd) & set(bsd) if torch.is_tensor(sd[k]) and sd[k].shape != bsd[k].shape]
        t1.update({"missing_vs_base": missing[:10], "extra_vs_base": extra[:10], "shape_mismatch": shape_bad[:10]})
        ok = ok and not missing and not extra and not shape_bad
        del bsd
    t1["pass"] = ok
    res["T1"] = t1
    return res


# ---------------------------------------------------------------- stage: generate

def stage_generate(
    models: Sequence[Tuple[str, Path] | Tuple[str, Path, Optional[Path]]],
    prompts: Dict[str, Path],
    model_dir: Path,
    out_dir: Path,
    device: Optional[str],
    case_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    import gc

    import torch
    from indextts.infer_v2_5 import IndexTTS2

    cases = [c for c in TEST_CASES if not case_ids or c[0] in case_ids]
    rows: List[Dict[str, object]] = []
    for entry in models:
        if len(entry) == 2:
            name, ckpt = entry
            cfg = None
        else:
            name, ckpt, cfg = entry
        if not ckpt.is_file():
            raise FileNotFoundError(f"{name}: checkpoint not found: {ckpt}")
        cfg_path = cfg if cfg is not None else (model_dir / "config.yaml")
        if not cfg_path.is_file():
            raise FileNotFoundError(f"{name}: config not found: {cfg_path}")
        print(f"\n== Loading model '{name}' from {ckpt} (cfg: {cfg_path})")
        tts = IndexTTS2(
            cfg_path=str(cfg_path),
            model_dir=str(model_dir),
            device=device,
            gpt_checkpoint=str(ckpt),
        )
        mdir = out_dir / name
        mdir.mkdir(parents=True, exist_ok=True)
        for case_id, lang, group, text in cases:
            wav = mdir / f"{case_id}.wav"
            t0 = time.perf_counter()
            row: Dict[str, object] = {"model": name, "case": case_id, "lang": lang, "group": group, "text": text, "wav": str(wav)}
            try:
                tts.infer(spk_audio_prompt=str(prompts[lang]), text=text, output_path=str(wav), lang=lang, verbose=False)
                if not wav.is_file() or wav.stat().st_size == 0:
                    row["reasons"] = ["missing_or_empty_wav"]
                else:
                    m = audio_metrics(wav)
                    row.update(m)
                    row["reasons"] = check_audio(m, lang, text)
            except Exception as exc:  # report, keep going
                row["reasons"] = [f"{type(exc).__name__}: {exc}"]
            row["gen_sec"] = round(time.perf_counter() - t0, 2)
            sec = float(row.get("audio_sec", 0.0) or 0.0)
            row["rtf"] = round(row["gen_sec"] / sec, 2) if sec > 0 else None
            row["pass"] = not row["reasons"]
            flag = "PASS" if row["pass"] else "FAIL " + "; ".join(row["reasons"])
            print(f"  [{name}] {case_id} {lang:<2} {sec:6.2f}s  {flag}")
            rows.append(row)
        del tts
        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return rows


# ---------------------------------------------------------------- reports

def write_listening_sheet(rows: Sequence[Dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "case", "lang", "text", "wav", "intelligibility_1to5", "naturalness_1to5", "speaker_match_1to5", "notes"])
        for r in rows:
            w.writerow([r["model"], r["case"], r["lang"], r["text"], r["wav"], "", "", "", ""])


def summarize(verify: Optional[Dict[str, object]], rows: Sequence[Dict[str, object]]) -> str:
    lines = ["# Khmer v2 local eval summary", ""]
    if verify:
        for t in ("T0", "T1"):
            v = verify.get(t, {})
            lines.append(f"- {t}: {'PASS' if v.get('pass') else 'FAIL'}")
        lines.append("")
    if rows:
        models = sorted({str(r["model"]) for r in rows})
        lines.append("| test | " + " | ".join(models) + " |")
        lines.append("|---|" + "---|" * len(models))
        for label, groups, lang in (("T2 km smoke", {"smoke"}, "km"), ("T3 zh/en regression", {"regression"}, None), ("T5 km edge", {"edge"}, "km")):
            cells = []
            for m in models:
                sel = [r for r in rows if r["model"] == m and r["group"] in groups and (lang is None or r["lang"] == lang)]
                ok = sum(1 for r in sel if r["pass"])
                if not sel:
                    cells.append("SKIP (not run)")
                    continue
                cells.append(f"{'PASS' if ok == len(sel) else 'FAIL'} {ok}/{len(sel)}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
        fails = [r for r in rows if not r["pass"]]
        if fails:
            lines.append("## Failed cases")
            for r in fails[:30]:
                lines.append(f"- {r['model']} {r['case']}: {'; '.join(r['reasons'])}")
    lines.append("")
    lines.append("T4 (listening) is manual: fill listening_sheet.csv, see docs/KHMER_V2_EVAL_PLAN.md.")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pass/fail eval for the Khmer v2 GPT checkpoint.")
    p.add_argument("--stage", choices=["verify", "generate", "all"], default="all")
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints_25/khmer_v2/gpt_best.pth"), help="v2 checkpoint for T0/T1.")
    p.add_argument("--base", type=Path, default=Path("checkpoints_25/gpt.pth"), help="Base gpt.pth for key/shape compare.")
    p.add_argument(
        "--models",
        type=str,
        default="base=checkpoints_25/gpt.pth,v1=checkpoints_25/gpt_best.pth,v2=checkpoints_25/khmer_v2/gpt_best.pth",
        help="Comma list name=path[@cfg] for generation.",
    )
    p.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    p.add_argument("--prompt", type=Path, default=None, help="Default reference WAV (5-10 s, clean).")
    p.add_argument("--prompt-km", type=Path, default=None)
    p.add_argument("--prompt-zh", type=Path, default=None)
    p.add_argument("--prompt-en", type=Path, default=None)
    p.add_argument("--cases", type=str, default="", help="Optional comma list of case ids (e.g. km01,zh01).")
    p.add_argument("--device", type=str, default=None, help="e.g. mps or cpu (default: auto).")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/eval_v2"))
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    verify = None
    rows: List[Dict[str, object]] = []

    if args.stage in ("verify", "all"):
        verify = stage_verify(args.ckpt, args.base)
        print(json.dumps({k: v for k, v in verify.items()}, ensure_ascii=False, indent=2, default=str))
        if args.stage == "all" and not (verify["T0"].get("pass") and verify["T1"].get("pass")):
            print("STOP: T0/T1 failed, skipping generation.")
            args.stage = "verify"

    if args.stage in ("generate", "all"):
        prompts = {
            "km": args.prompt_km or args.prompt,
            "zh": args.prompt_zh or args.prompt,
            "en": args.prompt_en or args.prompt,
        }
        missing = [k for k, v in prompts.items() if v is None or not Path(v).is_file()]
        if missing:
            raise SystemExit(f"Reference WAV missing for: {', '.join(missing)} (use --prompt or --prompt-<lang>)")
        case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
        rows = stage_generate(parse_models(args.models), prompts, args.model_dir, args.out_dir, args.device, case_ids)
        write_listening_sheet(rows, args.out_dir / "listening_sheet.csv")

    report = {"verify": verify, "results": rows}
    (args.out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summary = summarize(verify, rows)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Saved: {args.out_dir / 'report.json'}, {args.out_dir / 'summary.md'}")

    failed = False
    if verify and not (verify["T0"].get("pass") and verify["T1"].get("pass")):
        failed = True
    if any(not r["pass"] for r in rows):
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
