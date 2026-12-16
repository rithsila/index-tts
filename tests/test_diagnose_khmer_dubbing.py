"""Non-GPU unit tests for tools/diagnose_khmer_dubbing.py helpers."""

from __future__ import annotations

import math
from pathlib import Path
import wave

import numpy as np

from tools.diagnose_khmer_dubbing import (
    concat_wavs_with_silence,
    measure_wav_metrics,
    replace_khmer_spaces_with_comma,
    split_khmer_clauses,
)


def _write_sine_wav(path: Path, freq_hz: float, duration_sec: float, sr: int = 22050) -> None:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    samples = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    pcm16 = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def test_replace_khmer_spaces_with_comma() -> None:
    cue1 = "ផ្ទះក៏គ្មាន ឡានក៏គ្មាន ការងារក៏មិនទៀងទាត់។"
    assert replace_khmer_spaces_with_comma(cue1) == "ផ្ទះក៏គ្មាន, ឡានក៏គ្មាន, ការងារក៏មិនទៀងទាត់។"

    cue3 = "បាត់បង់ការងារ   មិនមែនថាបងបរាជ័យទេ។"
    assert replace_khmer_spaces_with_comma(cue3) == "បាត់បង់ការងារ, មិនមែនថាបងបរាជ័យទេ។"


def test_split_khmer_clauses() -> None:
    cue1 = "ផ្ទះក៏គ្មាន ឡានក៏គ្មាន ការងារក៏មិនទៀងទាត់។"
    assert split_khmer_clauses(cue1) == [
        "ផ្ទះក៏គ្មាន",
        "ឡានក៏គ្មាន",
        "ការងារក៏មិនទៀងទាត់។",
    ]

    cue_m = "ខ្ញុំភ្លេចយកលុយមក អ្នកបើកឡានខ្ញុំកំពុងមកហើយ។"
    assert split_khmer_clauses(cue_m) == [
        "ខ្ញុំភ្លេចយកលុយមក",
        "អ្នកបើកឡានខ្ញុំកំពុងមកហើយ។",
    ]


def test_concat_wavs_with_silence_and_pause_metric(tmp_path: Path) -> None:
    w1 = tmp_path / "c1.wav"
    w2 = tmp_path / "c2.wav"
    out = tmp_path / "merged.wav"
    _write_sine_wav(w1, 440.0, 0.5)
    _write_sine_wav(w2, 520.0, 0.5)

    concat_wavs_with_silence([w1, w2], out, pause_ms=180, fade_ms=10)
    assert out.is_file()

    metrics = measure_wav_metrics(out, "ផ្ទះក៏គ្មាន ឡានក៏គ្មាន")
    assert metrics["finite"] is True
    assert metrics["sample_rate"] == 22050
    assert 1.15 <= metrics["audio_sec"] <= 1.21
    assert 140.0 <= metrics["max_internal_pause_ms"] <= 220.0
    assert metrics["rms_dbfs"] > -40.0
    assert metrics["clip_ratio"] == 0.0
