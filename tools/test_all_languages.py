#!/usr/bin/env python3
"""Test all 6 IndexTTS-2.5 supported languages (ZH, EN, JA, AR, ES, KM)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence
import wave

DEFAULT_TEST_CASES: Dict[str, str] = {
    "zh": "你好，这是IndexTTS 2.5的中文语音测试，今天有25%的进度。",
    "en": "Hello, this is the IndexTTS 2.5 English voice test at 08:30.",
    "ja": "こんにちは、これはIndexTTS 2.5の日本語音声テストです。",
    "ar": "مرحبًا، هذا اختبار الصوت باللغة العربية في IndexTTS 2.5.",
    "es": "Hola, esta es la prueba de voz en español de IndexTTS 2.5.",
    "km": "សួស្តី។ នេះគឺជាការសាកល្បងសំឡេងភាសាខ្មែរ នៅម៉ោង 08:30 ឆ្នាំ ២០២៦។",
}

SUPPORTED_LANGS: List[str] = ["zh", "en", "ja", "ar", "es", "km"]


def parse_langs(langs_arg: str) -> List[str]:
    """Parse and validate a comma-separated list of language codes."""
    langs = [item.strip().lower() for item in langs_arg.split(",") if item.strip()]
    if not langs:
        raise ValueError("No languages specified.")
    unknown = [lang for lang in langs if lang not in DEFAULT_TEST_CASES]
    if unknown:
        raise ValueError(
            f"Unsupported language(s): {', '.join(unknown)}. "
            f"Choose from: {', '.join(SUPPORTED_LANGS)}"
        )
    return langs


def get_wav_duration_seconds(wav_path: Path) -> float:
    """Read duration in seconds from a PCM WAV file using stdlib wave."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def normalize_for_dry_run(text: str, lang: str, text_process=None, ja_process=None) -> str:
    """Apply the same text preprocessing path as IndexTTS2.infer_generator."""
    from indextts.utils.front import TextNormalizer
    from indextts.utils.km_tn import normalize_khmer_text
    from indextts.utils.nemo_tn import normalize_text as nemo_text_normalize

    tp = text_process or TextNormalizer()
    code = lang.lower()
    if code == "km":
        text = normalize_khmer_text(text)

    text = tp.clean_pattern.sub(lambda m: tp.char_rep_map[m.group()], text)

    if code in ("zh", "zhen", "en"):
        if tp.zh_normalizer is not None and tp.en_normalizer is not None:
            text = tp.normalize(text)
    elif code in ("ja", "es"):
        text = nemo_text_normalize(text, code)

    if code in ("ja", "zh", "zhen", "en"):
        text = text.lower()
    elif code == "es":
        text = text.upper()

    if code == "ja" and ja_process is not None:
        text = ja_process.process_ja_text(text)

    return text


def run_dry_run(langs: Sequence[str], texts: Optional[Dict[str, str]] = None) -> List[Dict[str, object]]:
    """Verify text preprocessing and language tokens offline without GPU or checkpoints."""
    from indextts.utils.front import TextNormalizer
    from indextts.utils.tokenizer import LANGUAGE_DICT, lang_to_token

    cases = dict(DEFAULT_TEST_CASES)
    if texts:
        cases.update(texts)

    tp = TextNormalizer()
    if any(lang in ("zh", "zhen", "en") for lang in langs):
        try:
            tp.load()
        except Exception as exc:
            print(f"[warn] TextNormalizer.load() skipped ({exc}); using clean_pattern only.")

    ja_process = None
    if "ja" in langs:
        try:
            from indextts.utils.ja_g2p import JapaneseG2PProcessor

            ja_process = JapaneseG2PProcessor()
        except Exception as exc:
            print(f"[warn] JapaneseG2PProcessor skipped ({exc}); using text without G2P.")

    results: List[Dict[str, object]] = []
    common_tok = LANGUAGE_DICT["common"]
    for lang in langs:
        raw_text = cases[lang]
        tok_id = lang_to_token(lang)
        norm_text = normalize_for_dry_run(raw_text, lang, text_process=tp, ja_process=ja_process)
        ok = bool(norm_text.strip()) and tok_id != common_tok
        results.append(
            {
                "lang": lang,
                "token_id": tok_id,
                "status": "ok" if ok else "failed",
                "raw_text": raw_text,
                "normalized_text": norm_text,
            }
        )
    return results


def run_inference_tests(
    langs: Sequence[str],
    prompt_path: Path,
    output_dir: Path,
    model_dir: Path,
    cfg_path: Optional[Path] = None,
    gpt_ckpt: Optional[Path] = None,
    use_bf16: bool = False,
    device: Optional[str] = None,
    min_duration_sec: float = 0.3,
) -> List[Dict[str, object]]:
    """Run full IndexTTS-2.5 inference for each requested language and write WAVs + report."""
    from indextts.infer_v2_5 import IndexTTS2

    if not prompt_path.is_file():
        raise FileNotFoundError(f"Reference audio not found: {prompt_path}")

    resolved_cfg = cfg_path if cfg_path is not None else model_dir / "config.yaml"
    if not resolved_cfg.is_file():
        raise FileNotFoundError(f"Config not found: {resolved_cfg}")

    if gpt_ckpt is not None and not gpt_ckpt.is_file():
        raise FileNotFoundError(f"GPT checkpoint not found: {gpt_ckpt}")

    output_dir.mkdir(parents=True, exist_ok=True)
    tts = IndexTTS2(
        cfg_path=str(resolved_cfg),
        model_dir=str(model_dir),
        use_bf16=use_bf16,
        device=device,
        gpt_checkpoint=str(gpt_ckpt) if gpt_ckpt is not None else None,
    )

    results: List[Dict[str, object]] = []
    for lang in langs:
        text = DEFAULT_TEST_CASES[lang]
        wav_path = output_dir / f"{lang}.wav"
        t0 = time.perf_counter()
        error_msg = None
        audio_sec = 0.0
        try:
            tts.infer(
                spk_audio_prompt=str(prompt_path),
                text=text,
                output_path=str(wav_path),
                lang=lang,
                verbose=False,
            )
            if not wav_path.is_file() or wav_path.stat().st_size == 0:
                error_msg = "missing_or_empty_wav"
            else:
                audio_sec = get_wav_duration_seconds(wav_path)
                if audio_sec < min_duration_sec:
                    error_msg = f"audio_too_short ({audio_sec:.2f}s < {min_duration_sec:.2f}s)"
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"

        gen_sec = time.perf_counter() - t0
        rtf = (gen_sec / audio_sec) if audio_sec > 0 else None
        results.append(
            {
                "lang": lang,
                "status": "ok" if error_msg is None else "failed",
                "wav_path": str(wav_path),
                "audio_sec": round(audio_sec, 3),
                "gen_sec": round(gen_sec, 3),
                "rtf": round(rtf, 3) if rtf is not None else None,
                "text": text,
                "error": error_msg,
            }
        )

    report = {
        "model_dir": str(model_dir),
        "cfg_path": str(resolved_cfg),
        "gpt_checkpoint": str(gpt_ckpt) if gpt_ckpt is not None else os.path.join(str(model_dir), str(tts.cfg.gpt_checkpoint)),
        "prompt_path": str(prompt_path),
        "results": results,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test all 6 IndexTTS-2.5 languages (zh, en, ja, ar, es, km)."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("checkpoints_25"),
        help="Path to IndexTTS-2.5 checkpoint directory (default: checkpoints_25).",
    )
    parser.add_argument(
        "--cfg-path",
        type=Path,
        default=None,
        help="Optional config.yaml path (defaults to <model-dir>/config.yaml).",
    )
    parser.add_argument(
        "--gpt-ckpt",
        type=Path,
        default=None,
        help="Optional GPT checkpoint override (keeps base gpt.pth untouched).",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        default=None,
        help="Path to a 5-10s reference WAV file (required unless --dry-run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/lang_test"),
        help="Directory for output WAVs and report.json (default: outputs/lang_test).",
    )
    parser.add_argument(
        "--langs",
        type=str,
        default=",".join(SUPPORTED_LANGS),
        help="Comma-separated language codes to test (default: zh,en,ja,ar,es,km).",
    )
    parser.add_argument("--bf16", action="store_true", help="Run GPT in bfloat16.")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. cuda:0, cpu).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check text normalization and language tokens offline without GPU or checkpoints.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.lang_list = parse_langs(args.langs)
    if not args.dry_run and args.prompt is None:
        parser.error("--prompt is required unless --dry-run is set.")
    return args


def _print_dry_run_summary(results: Sequence[Dict[str, object]]) -> None:
    print("LANG | TOKEN | STATUS | NORMALIZED TEXT")
    print("-" * 72)
    for row in results:
        print(
            f"{str(row['lang']).upper():<4} | {str(row['token_id']):<5} | "
            f"{str(row['status']):<6} | {row['normalized_text']}"
        )


def _print_inference_summary(results: Sequence[Dict[str, object]], output_dir: Path) -> None:
    print("LANG | STATUS | AUDIO(s) | GEN(s) | RTF   | WAV")
    print("-" * 72)
    for row in results:
        rtf_str = f"{row['rtf']:.2f}" if row["rtf"] is not None else "-"
        line = (
            f"{str(row['lang']).upper():<4} | {str(row['status']):<6} | "
            f"{row['audio_sec']:>8.2f} | {row['gen_sec']:>6.2f} | {rtf_str:>5} | {row['wav_path']}"
        )
        if row["error"]:
            line += f" ({row['error']})"
        print(line)
    print(f"\nSaved report: {output_dir / 'report.json'}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        results = run_dry_run(args.lang_list)
        _print_dry_run_summary(results)
    else:
        results = run_inference_tests(
            langs=args.lang_list,
            prompt_path=args.prompt,
            output_dir=args.output_dir,
            model_dir=args.model_dir,
            cfg_path=args.cfg_path,
            gpt_ckpt=args.gpt_ckpt,
            use_bf16=args.bf16,
            device=args.device,
        )
        _print_inference_summary(results, args.output_dir)

    failed = [r for r in results if r["status"] != "ok"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
