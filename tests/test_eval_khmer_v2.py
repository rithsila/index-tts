"""Non-GPU tests for tools/eval_khmer_v2.py metric helpers."""

import math
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from tools.eval_khmer_v2 import TEST_CASES, audio_metrics, check_audio, parse_models, stage_generate


def _write_wav(path: Path, samples: np.ndarray, rate: int = 22050) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def test_tone_passes(tmp_path):
    t = np.arange(int(22050 * 2.0)) / 22050
    p = tmp_path / "tone.wav"
    _write_wav(p, 0.3 * np.sin(2 * math.pi * 220 * t))
    m = audio_metrics(p)
    assert m["audio_sec"] == pytest.approx(2.0, abs=0.01)
    assert m["finite"] and m["clip_ratio"] == 0.0
    assert check_audio(m, "km", "ខ្ញុំយល់ហើយ") == []


def test_silence_and_too_long_fail(tmp_path):
    p = tmp_path / "silent.wav"
    _write_wav(p, np.zeros(22050 * 30))
    reasons = check_audio(audio_metrics(p), "km", "បាទ")
    assert any(r.startswith("near_silence") for r in reasons)
    assert any(r.startswith("too_long") for r in reasons)


def test_clipping_and_too_short_fail(tmp_path):
    p = tmp_path / "clip.wav"
    _write_wav(p, np.ones(2205))
    reasons = check_audio(audio_metrics(p), "en", "The quick brown fox jumps over the lazy dog.")
    assert any(r.startswith("clipping") for r in reasons)
    assert any(r.startswith("too_short") for r in reasons)


def test_parse_models_and_cases():
    models = parse_models("base=a/gpt.pth, v2=b/gpt_best.pth")
    assert models == [
        ("base", Path("a/gpt.pth"), None),
        ("v2", Path("b/gpt_best.pth"), None),
    ]
    v3_models = parse_models("v2=a/gpt.pth, v3=b/gpt_best.pth@checkpoints_25/config_khmer_v3.yaml")
    assert v3_models == [
        ("v2", Path("a/gpt.pth"), None),
        ("v3", Path("b/gpt_best.pth"), Path("checkpoints_25/config_khmer_v3.yaml")),
    ]
    for bad in ("nopath", "=a/gpt.pth", "v3=", "v3=a/gpt.pth@", "v3=@cfg.yaml", " "):
        with pytest.raises(ValueError):
            parse_models(bad)
    ids = [c[0] for c in TEST_CASES]
    assert len(ids) == len(set(ids))
    assert {c[1] for c in TEST_CASES} == {"km", "zh", "en"}


def test_stage_generate_uses_per_model_cfg(tmp_path, monkeypatch):
    model_dir = tmp_path / "checkpoints_25"
    model_dir.mkdir()
    default_cfg = model_dir / "config.yaml"
    v3_cfg = model_dir / "config_khmer_v3.yaml"
    default_cfg.write_text("gpt: {}\n", encoding="utf-8")
    v3_cfg.write_text("gpt: {khmer_char_tokens: true}\n", encoding="utf-8")
    ckpt_v2 = model_dir / "gpt.pth"
    ckpt_v3 = model_dir / "gpt_v3.pth"
    ckpt_v2.write_bytes(b"v2")
    ckpt_v3.write_bytes(b"v3")
    ref = tmp_path / "ref.wav"
    t = np.arange(int(22050 * 2.0)) / 22050
    _write_wav(ref, 0.3 * np.sin(2 * math.pi * 220 * t))

    seen = []

    class FakeIndexTTS2:
        def __init__(self, *, cfg_path, model_dir, device, gpt_checkpoint):
            seen.append((cfg_path, model_dir, gpt_checkpoint))

        def infer(self, *, spk_audio_prompt, text, output_path, lang, verbose=False):
            _write_wav(Path(output_path), 0.3 * np.sin(2 * math.pi * 220 * t))

    fake_mod = types.ModuleType("indextts.infer_v2_5")
    fake_mod.IndexTTS2 = FakeIndexTTS2
    monkeypatch.setitem(sys.modules, "indextts.infer_v2_5", fake_mod)

    models = parse_models(f"v2={ckpt_v2},v3={ckpt_v3}@{v3_cfg}")
    rows = stage_generate(models, {"km": ref}, model_dir, tmp_path / "out", "cpu", case_ids=["km05"])
    assert len(rows) == 2 and all(r["pass"] for r in rows)
    assert seen == [
        (str(default_cfg), str(model_dir), str(ckpt_v2)),
        (str(v3_cfg), str(model_dir), str(ckpt_v3)),
    ]
