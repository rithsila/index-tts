"""Offline non-GPU unit tests for tools/prepare_khmer_dataset.py."""

import json
from pathlib import Path
import wave

import numpy as np

from tools.prepare_khmer_dataset import (
    clean_khmer_transcript,
    parse_local_tsv,
    parse_openslr42_index,
    prepare_dataset,
    process_audio_array,
    save_mono_pcm16_wav,
)


def _sine_wave(seconds: float, sr: int = 16000, amp: float = 0.2, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_clean_khmer_transcript_normalizes_digits_and_punctuation():
    assert clean_khmer_transcript("សួស្តី ២០២៦។") == "សួស្តី ពីរពាន់ម្ភៃប្រាំមួយ."


def test_process_audio_array_resamples_and_normalizes():
    audio = _sine_wave(2.0, sr=16000, amp=0.2)
    processed, duration, reason = process_audio_array(
        audio, orig_sr=16000, target_sr=22050, trim_db=30.0
    )
    assert reason is None
    assert processed is not None
    assert abs(duration - 2.0) < 0.05
    assert abs(len(processed) - 44100) <= 1024
    assert 0.88 <= float(np.max(np.abs(processed))) <= 0.91


def test_process_audio_array_filters_short_long_and_silent():
    _, _, short_reason = process_audio_array(_sine_wave(0.3, sr=22050), orig_sr=22050, min_duration=1.0)
    assert short_reason == "too_short"

    _, _, long_reason = process_audio_array(_sine_wave(5.0, sr=22050), orig_sr=22050, max_duration=3.0)
    assert long_reason == "too_long"

    silent = np.zeros(22050 * 2, dtype=np.float32)
    _, _, quiet_reason = process_audio_array(silent, orig_sr=22050)
    assert quiet_reason == "too_quiet"


def test_prepare_dataset_end_to_end_openslr42_format(tmp_path: Path):
    raw_dir = tmp_path / "raw_openslr42"
    wavs_dir = raw_dir / "wavs"
    wavs_dir.mkdir(parents=True)

    save_mono_pcm16_wav(wavs_dir / "khm_0001_01.wav", _sine_wave(2.0, sr=16000, amp=0.2), 16000)
    save_mono_pcm16_wav(wavs_dir / "khm_0001_02.wav", _sine_wave(2.5, sr=16000, amp=0.3), 16000)
    save_mono_pcm16_wav(wavs_dir / "khm_0001_03.wav", np.zeros(32000, dtype=np.float32), 16000)
    save_mono_pcm16_wav(wavs_dir / "khm_0001_04.wav", _sine_wave(2.0, sr=16000, amp=0.2), 16000)
    save_mono_pcm16_wav(wavs_dir / "khm_0001_05.wav", _sine_wave(0.2, sr=16000, amp=0.2), 16000)

    index_path = raw_dir / "line_index.tsv"
    index_path.write_text(
        "\n".join(
            [
                "khm_0001_01\tunused\tសួស្តី ២០២៦។",
                "khm_0001_02\tunused\tតម្លៃ 5000៛ ថ្ងៃនេះ។",
                "khm_0001_03\tunused\tសំឡេងស្ងាត់។",
                "khm_0001_04\tunused\tHello world only",
                "khm_0001_05\tunused\tខ្លីពេក។",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    items = parse_openslr42_index(index_path, wavs_dir)
    out_dir = tmp_path / "formatted"
    summary = prepare_dataset(items, out_dir, val_ratio=0.5, seed=42)

    assert summary["kept"] == 2
    assert summary["train"] == 1
    assert summary["val"] == 1
    assert summary["skipped"] == {"no_khmer": 1, "too_quiet": 1, "too_short": 1}

    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary == summary

    train_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val_rows = [json.loads(line) for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) == 1 and len(val_rows) == 1

    for row in train_rows + val_rows:
        assert row["lang"] == "km"
        assert row["speaker"] == "openslr42_0001"
        wav_file = out_dir / row["audio_path"]
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 22050


def test_parse_local_common_voice_tsv(tmp_path: Path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    clip_path = clips_dir / "clip1.wav"
    save_mono_pcm16_wav(clip_path, _sine_wave(1.5, sr=22050), 22050)

    tsv_path = tmp_path / "validated.tsv"
    tsv_path.write_text(
        "client_id\tpath\tsentence\n"
        "spk_abc\tclip1.wav\tជម្រាបសួរ។\n",
        encoding="utf-8",
    )

    items = parse_local_tsv(tsv_path, clips_dir)
    assert len(items) == 1
    assert items[0]["audio_path"] == clip_path
    assert items[0]["text"] == "ជម្រាបសួរ។"
    assert items[0]["speaker"] == "spk_abc"
