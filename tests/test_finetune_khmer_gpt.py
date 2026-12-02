"""CPU-only unit tests for tools/finetune_khmer_gpt.py (no GPU or checkpoints needed)."""

import json
from pathlib import Path

import torch

from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.tokenizer import lang_to_token
from tools.finetune_khmer_gpt import (
    KhmerFeatureDataset,
    build_parser,
    collate_feature_batch,
    compute_gpt_training_loss,
    save_gpt_checkpoint,
)


def _tiny_gpt() -> UnifiedVoice:
    return UnifiedVoice(
        layers=2,
        model_dim=64,
        heads=2,
        max_text_tokens=32,
        max_mel_tokens=64,
        max_conditioning_inputs=1,
        number_text_tokens=128,
        start_text_token=0,
        stop_text_token=1,
        number_mel_codes=256,
        start_mel_token=254,
        stop_mel_token=255,
        checkpointing=False,
        spk_cond_mode="campplus",
        emo_condition_module={
            "output_size": 64,
            "linear_units": 128,
            "attention_heads": 2,
            "num_blocks": 1,
            "input_layer": "linear",
            "perceiver_mult": 2,
        },
    )


def _fake_item(text_len: int, mel_len: int, w2v_len: int) -> dict:
    return {
        "text_tokens": torch.randint(2, 100, (text_len,), dtype=torch.long),
        "mel_codes": torch.randint(0, 200, (mel_len,), dtype=torch.long),
        "campplus_emb": torch.randn(192, dtype=torch.float32),
        "w2v_feat": torch.randn(w2v_len, 1024, dtype=torch.float32),
        "lang_id": lang_to_token("km"),
    }


def test_collate_feature_batch_pads_variable_lengths(tmp_path: Path):
    items = [_fake_item(5, 12, 8), _fake_item(9, 7, 11)]
    index_path = tmp_path / "train_index.jsonl"
    pt_dir = tmp_path / "pt"
    pt_dir.mkdir()
    records = []
    for idx, item in enumerate(items):
        rel = Path("pt") / f"sample_{idx}.pt"
        torch.save(item, tmp_path / rel)
        records.append({"id": f"s{idx}", "feature_path": rel.as_posix()})
    index_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )

    ds = KhmerFeatureDataset(index_path)
    assert len(ds) == 2
    batch = collate_feature_batch([ds[0], ds[1]], stop_text_token=1, stop_mel_token=255)

    assert batch["text_tokens"].shape == (2, 9)
    assert batch["text_lengths"].tolist() == [5, 9]
    assert batch["mel_codes"].shape == (2, 12)
    assert batch["mel_lengths"].tolist() == [12, 7]
    assert batch["w2v_feat"].shape == (2, 11, 1024)
    assert batch["w2v_lengths"].tolist() == [8, 11]
    assert batch["campplus_emb"].shape == (2, 192)
    assert batch["lang_ids"].tolist() == [lang_to_token("km"), lang_to_token("km")]


def test_compute_gpt_training_loss_and_backward_on_cpu():
    torch.manual_seed(0)
    gpt = _tiny_gpt()
    gpt.train()

    batch = collate_feature_batch(
        [_fake_item(6, 10, 8), _fake_item(4, 7, 6)],
        stop_text_token=gpt.stop_text_token,
        stop_mel_token=gpt.stop_mel_token,
    )
    losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)

    for key in ("loss", "mel_loss", "text_loss"):
        assert torch.isfinite(losses[key])
        assert losses[key].item() > 0.0

    losses["loss"].backward()
    assert gpt.lang_embedding.weight.grad is not None
    assert gpt.lang_embedding.weight.grad.abs().sum().item() > 0.0
    assert gpt.text_embedding.weight.grad is not None
    assert gpt.text_embedding.weight.grad.abs().sum().item() > 0.0
    assert gpt.mel_head.weight.grad is not None
    assert gpt.mel_head.weight.grad.abs().sum().item() > 0.0


def test_save_and_load_gpt_checkpoint_round_trip(tmp_path: Path):
    gpt_src = _tiny_gpt()
    ckpt_path = tmp_path / "gpt_best.pth"
    save_gpt_checkpoint(gpt_src, ckpt_path, meta={"epoch": 1})

    gpt_dst = _tiny_gpt()
    load_checkpoint(gpt_dst, str(ckpt_path))

    for key, src_tensor in gpt_src.state_dict().items():
        assert torch.equal(src_tensor, gpt_dst.state_dict()[key])


def test_cli_subcommands_parse():
    parser = build_parser()
    ext_args = parser.parse_args(
        ["extract", "--dataset-dir", "d", "--features-dir", "f", "--model-dir", "m"]
    )
    assert ext_args.command == "extract"
    assert ext_args.dataset_dir == Path("d")

    trn_args = parser.parse_args(
        ["train", "--features-dir", "f", "--output-dir", "o", "--epochs", "5", "--bf16"]
    )
    assert trn_args.command == "train"
    assert trn_args.epochs == 5
    assert trn_args.bf16 is True
