"""Non-GPU tests for tools/eval_khmer_v2.py metric helpers."""

import math
import wave
from pathlib import Path

import numpy as np
import pytest

from tools.eval_khmer_v2 import TEST_CASES, audio_metrics, check_audio, parse_models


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
    assert [m[0] for m in models] == ["base", "v2"]
    with pytest.raises(ValueError):
        parse_models("nopath")
    ids = [c[0] for c in TEST_CASES]
    assert len(ids) == len(set(ids))
    assert {c[1] for c in TEST_CASES} == {"km", "zh", "en"}
