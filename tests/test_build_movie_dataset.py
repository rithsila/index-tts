"""Offline CPU unit tests for tools/build_movie_dataset.py."""

import json
from pathlib import Path
from typing import List, Sequence

import numpy as np

from tools.build_movie_dataset import (
    build_movie_dataset,
    build_parser,
    estimate_snr_db,
    merge_and_bound_segments,
    remove_overlapping_intervals,
    segment_audio_vad,
)
from tools.prepare_khmer_dataset import save_mono_pcm16_wav


def _speech_like_wave(seconds: float, sr: int = 16000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)


def test_remove_overlapping_intervals_drops_multi_speaker_overlap():
    turns = [
        (0.0, 4.0, "SPEAKER_00"),
        (2.0, 5.0, "SPEAKER_01"),
        (6.0, 8.0, "SPEAKER_00"),
    ]
    clean = remove_overlapping_intervals(turns, overlap_pad=0.05)
    assert len(clean) == 3
    assert clean[0] == (0.0, 1.95, "SPEAKER_00")
    assert clean[1] == (4.05, 5.0, "SPEAKER_01")
    assert clean[2] == (6.0, 8.0, "SPEAKER_00")


def test_merge_and_bound_segments_merges_gaps_splits_long_and_drops_short():
    turns = [
        (0.0, 1.2, "A"),
        (1.4, 3.0, "A"),   # gap=0.2 <= 0.4 -> merges to (0.0, 3.0, A)
        (4.0, 4.5, "B"),   # dur=0.5 < 1.5 -> dropped
        (5.0, 17.0, "C"),  # dur=12.0 > max_duration=8.0 -> split into 2x 6.0s
    ]
    bounded = merge_and_bound_segments(
        turns, min_duration=1.5, max_duration=8.0, merge_gap=0.4
    )
    assert bounded == [
        (0.0, 3.0, "A"),
        (5.0, 11.0, "C"),
        (11.0, 17.0, "C"),
    ]


def test_estimate_snr_db_distinguishes_clean_speech_from_constant_noise():
    sr = 16000
    clean_with_pause = np.concatenate(
        [
            np.full(sr, 0.002, dtype=np.float32),
            _speech_like_wave(2.0, sr=sr, amp=0.3),
        ]
    )
    constant_noise = _speech_like_wave(3.0, sr=sr, amp=0.3)
    assert estimate_snr_db(clean_with_pause, sr) > 20.0
    assert estimate_snr_db(constant_noise, sr) < 3.0


def test_segment_audio_vad_splits_utterances_across_silence():
    sr = 16000
    audio = np.concatenate(
        [
            _speech_like_wave(2.0, sr=sr),
            np.zeros(sr * 2, dtype=np.float32),
            _speech_like_wave(2.5, sr=sr),
        ]
    )
    segs = segment_audio_vad(audio, sr=sr, min_duration=1.5, max_duration=14.0, merge_gap=0.4)
    assert len(segs) == 2
    assert all(1.5 <= (e - s) <= 3.0 for s, e, _ in segs)


def test_build_movie_dataset_end_to_end_and_resume(tmp_path: Path):
    in_dir = tmp_path / "vocals"
    in_dir.mkdir()
    sr = 16000

    # File 1: 2 speech segments separated by 2s silence
    wav1 = np.concatenate(
        [
            _speech_like_wave(2.0, sr=sr),
            np.zeros(sr * 2, dtype=np.float32),
            _speech_like_wave(2.0, sr=sr),
        ]
    )
    save_mono_pcm16_wav(in_dir / "ep01.wav", wav1, sr)

    asr_calls: List[List[Path]] = []

    def fake_asr(paths: Sequence[Path]) -> List[str]:
        asr_calls.append(list(paths))
        out = []
        for idx, _ in enumerate(paths):
            # Seg 0 clean Khmer, Seg 1 too short text (fails min_cps=3.0)
            out.append("សួស្តី កម្ពុជា" if idx == 0 else "ក")
        return out

    out_dir = tmp_path / "movie_ds"
    summary1 = build_movie_dataset(
        input_dir=in_dir,
        output_dir=out_dir,
        segmenter="vad",
        transcriber=fake_asr,
        min_cps=3.0,
        max_cps=30.0,
        val_ratio=0.0,
        resume=True,
    )
    assert len(asr_calls) == 1
    assert summary1["kept"] == 1
    assert summary1["skipped"] == {"cps_too_low": 1}
    assert (out_dir / "metadata.tsv").exists()

    # Rejected WAV should be deleted, kept WAV must exist
    wav_files = list((out_dir / "wavs").glob("*.wav"))
    assert len(wav_files) == 1

    rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["text"] == "សួស្តីកម្ពុជា"
    assert rows[0]["source"] == "movie"
    assert rows[0]["lang"] == "km"

    # Add a second file and resume: ep01 must NOT be re-transcribed
    save_mono_pcm16_wav(in_dir / "ep02.wav", _speech_like_wave(2.2, sr=sr), sr)
    summary2 = build_movie_dataset(
        input_dir=in_dir,
        output_dir=out_dir,
        segmenter="vad",
        transcriber=fake_asr,
        min_cps=3.0,
        max_cps=30.0,
        val_ratio=0.5,
        val_by_speaker=True,
        resume=True,
    )
    assert len(asr_calls) == 2
    assert summary2["kept"] == 2
    assert summary2["train"] == 1 and summary2["val"] == 1


def test_cli_parser_defaults_and_overrides():
    parser = build_parser()
    args = parser.parse_args(["--input-dir", "v_in"])
    assert args.segmenter == "pyannote"
    assert args.asr_model == "seanghay/Qwen3-ASR-0.6B-Khmer"
    assert args.collapse_khmer_spaces is True
    assert args.val_by_speaker is True

    ovr = parser.parse_args(
        ["--input-dir", "v_in", "--segmenter", "vad", "--no-collapse-khmer-spaces", "--resume"]
    )
    assert ovr.segmenter == "vad"
    assert ovr.collapse_khmer_spaces is False
    assert ovr.resume is True
