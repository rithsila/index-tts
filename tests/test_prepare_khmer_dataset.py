"""Offline non-GPU unit tests for tools/prepare_khmer_dataset.py."""

import json
from pathlib import Path
import sys
import types
import wave

import numpy as np

from tools.prepare_khmer_dataset import (
    clean_khmer_transcript,
    iter_fleurs_km,
    iter_hf_dataset,
    merge_datasets,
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


def test_collapse_khmer_word_spaces():
    assert clean_khmer_transcript("ថ្ងៃ នេះ ២០២៦។") == "ថ្ងៃ នេះ ពីរពាន់ម្ភៃប្រាំមួយ."
    assert (
        clean_khmer_transcript("ថ្ងៃ នេះ ២០២៦។", collapse_khmer_spaces=True)
        == "ថ្ងៃនេះពីរពាន់ម្ភៃប្រាំមួយ."
    )


def test_iter_fleurs_km_all_splits_and_parquet_revision(monkeypatch):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        split_name = kwargs["split"]
        return [
            {
                "id": 10 if split_name == "train" else 20,
                "audio": {"array": _sine_wave(1.5, sr=16000), "sampling_rate": 16000},
                "raw_transcription": f"សួស្តី {split_name}",
                "gender": 1 if split_name == "train" else 0,
            }
        ]

    fake_datasets = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    items = list(iter_fleurs_km(split="all"))
    assert len(items) == 3
    assert [c[1]["split"] for c in calls] == ["train", "validation", "test"]
    assert all(c[0] == ("parquet",) for c in calls)
    for split_name, call in zip(("train", "validation", "test"), calls):
        assert call[1]["data_files"] == {
            split_name: f"hf://datasets/google/fleurs@refs/convert/parquet/km_kh/{split_name}/*.parquet"
        }
    assert [it["id"] for it in items] == ["train_10", "validation_20", "test_20"]
    assert items[0]["speaker"] == "fleurs_1"
    assert items[0]["source"] == "fleurs"


def test_iter_hf_dataset_generic_and_streaming(monkeypatch, tmp_path: Path):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [
            {
                "sentence_id": "utt1",
                "sentence": "សួស្តីកម្ពុជា។",
                "speaker": "spk1",
                "audio": {"array": _sine_wave(2.0, sr=16000), "sampling_rate": 16000},
            },
            {
                "sentence_id": "utt2",
                "sentence": "អរគុណច្រើន។",
                "speaker": "spk2",
                "audio": {"array": _sine_wave(2.0, sr=16000), "sampling_rate": 16000},
            },
            {
                "sentence_id": "utt3",
                "sentence": "លាហើយ។",
                "speaker": "spk3",
                "audio": {"array": _sine_wave(2.0, sr=16000), "sampling_rate": 16000},
            },
        ]

    fake_datasets = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    items = iter_hf_dataset(
        repo_id="sengtha/iany-khmer-voice",
        text_col="sentence",
        speaker_col="speaker",
        streaming=True,
    )
    out_dir = tmp_path / "hf_out"
    summary = prepare_dataset(items, out_dir, val_ratio=0.5, limit=2)

    assert len(calls) == 1
    assert calls[0][0] == ("sengtha/iany-khmer-voice",)
    assert calls[0][1]["streaming"] is True
    assert summary["kept"] == 2
    assert (out_dir / "wavs" / "iany-khmer-voice_utt1.wav").exists()


def test_merge_datasets_combines_dedups_and_rebuilds_manifests(tmp_path: Path):
    ds1 = tmp_path / "ds1"
    ds2 = tmp_path / "ds2"
    (ds1 / "wavs").mkdir(parents=True)
    (ds2 / "wavs").mkdir(parents=True)

    save_mono_pcm16_wav(ds1 / "wavs" / "openslr42_100.wav", _sine_wave(2.0, sr=22050), 22050)
    save_mono_pcm16_wav(ds2 / "wavs" / "fleurs_100.wav", _sine_wave(2.0, sr=22050), 22050)

    row1 = {
        "id": "100",
        "audio_path": "wavs/openslr42_100.wav",
        "text": "សួស្តី",
        "duration": 2.0,
        "speaker": "openslr42_0001",
        "source": "openslr42",
        "lang": "km",
    }
    row2 = {
        "id": "100",
        "audio_path": "wavs/fleurs_100.wav",
        "text": "អរគុណ",
        "duration": 2.0,
        "speaker": "fleurs_0",
        "source": "fleurs",
        "lang": "km",
    }

    (ds1 / "train.jsonl").write_text(json.dumps(row1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ds1 / "val.jsonl").write_text(json.dumps(row1, ensure_ascii=False) + "\n", encoding="utf-8")
    (ds2 / "train.jsonl").write_text(json.dumps(row2, ensure_ascii=False) + "\n", encoding="utf-8")

    merged_dir = tmp_path / "merged"
    summary = merge_datasets([ds1, ds2], merged_dir, val_ratio=0.5, seed=42)

    assert summary["kept"] == 2
    assert summary["train"] == 1
    assert summary["val"] == 1
    assert summary["sources"] == {"fleurs": 1, "openslr42": 1}
    assert summary["skipped"] == {"duplicate_id": 1}

    all_rows = [
        json.loads(line)
        for name in ("train.jsonl", "val.jsonl")
        for line in (merged_dir / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sorted(r["id"] for r in all_rows) == ["fleurs_100", "openslr42_100"]
    for row in all_rows:
        assert (merged_dir / row["audio_path"]).exists()


def test_process_audio_array_rejects_clipped_audio():
    clipped = np.ones(22050 * 2, dtype=np.float32)
    _, _, reason = process_audio_array(clipped, orig_sr=22050, max_clip_ratio=0.01)
    assert reason == "clipped"

    clean, _, clean_reason = process_audio_array(
        _sine_wave(2.0, sr=22050, amp=0.5), orig_sr=22050, max_clip_ratio=0.01
    )
    assert clean_reason is None
    assert clean is not None


def test_prepare_dataset_multilang_zh_en_and_max_hours(tmp_path: Path):
    en_items = [
        {"id": "e1", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "Hello World!", "speaker": "en1"},
        {"id": "e2", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "១២៣៤", "speaker": "en1"},
        {"id": "e3", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "Second Line!", "speaker": "en2"},
        {"id": "e4", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "Should stop before this", "speaker": "en2"},
    ]
    en_out = tmp_path / "en_out"
    en_summary = prepare_dataset(
        en_items,
        en_out,
        lang="en",
        val_ratio=0.5,
        max_hours=3.0 / 3600.0,
    )
    assert en_summary["kept"] == 2
    assert en_summary["skipped"] == {"wrong_script": 1}
    assert en_summary["lang_hours"] == {"en": en_summary["total_hours"]}
    en_rows = [json.loads(line) for line in (en_out / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert en_rows[0]["lang"] == "en"
    assert en_rows[0]["text"] in ("hello world!", "second line!")

    zh_items = [
        {"id": "z1", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "你好世界", "speaker": "zh1"},
        {"id": "z2", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "English only", "speaker": "zh1"},
    ]
    zh_summary = prepare_dataset(zh_items, tmp_path / "zh_out", lang="zh", val_ratio=0.0)
    assert zh_summary["kept"] == 1
    assert zh_summary["skipped"] == {"wrong_script": 1}
    assert "zh" in zh_summary["lang_hours"]


def test_prepare_dataset_filters_speaking_rate_cps(tmp_path: Path):
    items = [
        {"id": "ok", "audio_array": _sine_wave(2.0, 16000), "sample_rate": 16000, "text": "សួស្តីកម្ពុជា", "speaker": "s1"},
        {"id": "low", "audio_array": _sine_wave(10.0, 16000), "sample_rate": 16000, "text": "កខ", "speaker": "s1"},
        {"id": "high", "audio_array": _sine_wave(1.5, 16000), "sample_rate": 16000, "text": "ក" * 80, "speaker": "s1"},
    ]
    summary = prepare_dataset(
        items,
        tmp_path / "cps_out",
        lang="km",
        min_cps=3.0,
        max_cps=25.0,
        val_ratio=0.0,
    )
    assert summary["kept"] == 1
    assert summary["skipped"] == {"cps_too_high": 1, "cps_too_low": 1}


def test_prepare_dataset_val_by_speaker_has_zero_overlap(tmp_path: Path):
    items = [
        {
            "id": f"u_{spk}_{j}",
            "audio_array": _sine_wave(2.0, 16000),
            "sample_rate": 16000,
            "text": "សួស្តីអ្នកទាំងអស់គ្នា",
            "speaker": spk,
        }
        for spk in ("spk1", "spk2", "spk3")
        for j in range(2)
    ]
    out_dir = tmp_path / "spk_split"
    summary = prepare_dataset(items, out_dir, val_ratio=0.33, val_by_speaker=True, seed=42)
    assert summary["kept"] == 6
    assert summary["train"] > 0 and summary["val"] > 0

    train_spks = {
        json.loads(line)["speaker"]
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    val_spks = {
        json.loads(line)["speaker"]
        for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert train_spks and val_spks
    assert train_spks.isdisjoint(val_spks)


def test_iter_hf_dataset_nested_columns_and_data_files(monkeypatch):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [
            {
                "id": "em_utt1",
                "mp3": {"array": _sine_wave(2.0, sr=16000), "sampling_rate": 16000},
                "json": {"text": "Hello world!", "speaker": "em_spk1"},
            }
        ]

    fake_datasets = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    items = list(
        iter_hf_dataset(
            repo_id="amphion/Emilia-Dataset",
            data_files="EN/*.tar",
            audio_col="mp3",
            text_col="json.text",
            speaker_col="json.speaker",
            streaming=True,
        )
    )
    assert len(items) == 1
    assert calls[0][1]["data_files"] == "EN/*.tar"
    assert calls[0][1]["streaming"] is True
    assert items[0]["text"] == "Hello world!"
    assert items[0]["speaker"] == "Emilia-Dataset_em_spk1"
