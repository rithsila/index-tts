"""CPU-only unit tests for tools/finetune_khmer_gpt.py (no GPU or checkpoints needed)."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.tokenizer import lang_to_token
from tools.finetune_khmer_gpt import (
    CONDITIONING_MODULE_NAMES,
    KhmerFeatureDataset,
    LoRAConv1D,
    ReplayMixedDataset,
    _evaluate,
    apply_lora_to_gpt,
    build_parser,
    collate_feature_batch,
    compute_gpt_training_loss,
    freeze_conditioning_modules,
    load_training_state,
    resolve_feature_index,
    save_feature_shards,
    save_gpt_checkpoint,
    save_training_state,
)


def _tiny_gpt(checkpointing: bool = False) -> UnifiedVoice:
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
        checkpointing=checkpointing,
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
        [
            "train",
            "--features-dir",
            "f",
            "--output-dir",
            "o",
            "--epochs",
            "5",
            "--lora",
            "--lora-r",
            "8",
            "--bf16",
        ]
    )
    assert trn_args.command == "train"
    assert trn_args.epochs == 5
    assert trn_args.lora is True
    assert trn_args.lora_r == 8
    assert trn_args.bf16 is True


def test_lora_mode_freezes_base_and_trains_adapters_on_cpu():
    torch.manual_seed(1)
    gpt = _tiny_gpt()
    stats = apply_lora_to_gpt(gpt, r=4, alpha=8.0, dropout=0.0)
    assert stats["replaced_layers"] > 0
    assert 0 < stats["trainable_params"] < stats["total_params"]

    gpt.train()
    batch = collate_feature_batch(
        [_fake_item(6, 10, 8), _fake_item(4, 7, 6)],
        stop_text_token=gpt.stop_text_token,
        stop_mel_token=gpt.stop_mel_token,
    )
    losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)
    losses["loss"].backward()

    lora_mods = [m for m in gpt.modules() if isinstance(m, LoRAConv1D)]
    assert len(lora_mods) == stats["replaced_layers"]
    assert lora_mods[0].base.weight.grad is None
    assert lora_mods[0].lora_A.grad is not None
    assert lora_mods[0].lora_B.grad is not None
    assert lora_mods[0].lora_B.grad.abs().sum().item() > 0.0
    assert gpt.lang_embedding.weight.grad is not None
    assert gpt.lang_embedding.weight.grad.abs().sum().item() > 0.0


def test_lora_merged_checkpoint_matches_wrapped_model(tmp_path: Path):
    torch.manual_seed(2)
    gpt_lora = _tiny_gpt()
    apply_lora_to_gpt(gpt_lora, r=4, alpha=8.0, dropout=0.0)
    with torch.no_grad():
        for mod in gpt_lora.modules():
            if isinstance(mod, LoRAConv1D):
                mod.lora_B.normal_(std=0.05)

    ckpt_path = tmp_path / "gpt_lora_merged.pth"
    save_gpt_checkpoint(gpt_lora, ckpt_path, meta={"lora": True})

    gpt_plain = _tiny_gpt()
    load_checkpoint(gpt_plain, str(ckpt_path))
    gpt_lora.eval()
    gpt_plain.eval()

    batch = collate_feature_batch(
        [_fake_item(5, 9, 7)],
        stop_text_token=gpt_plain.stop_text_token,
        stop_mel_token=gpt_plain.stop_mel_token,
    )
    with torch.no_grad():
        loss_lora = compute_gpt_training_loss(gpt_lora, batch)["loss"]
        loss_plain = compute_gpt_training_loss(gpt_plain, batch)["loss"]
    assert torch.allclose(loss_lora, loss_plain, atol=1e-5)


def test_compute_gpt_training_loss_invariant_to_batch_padding():
    torch.manual_seed(42)
    gpt = _tiny_gpt()
    gpt.eval()

    short_item = _fake_item(text_len=6, mel_len=10, w2v_len=8)
    long_item = _fake_item(text_len=30, mel_len=40, w2v_len=10)

    b_alone = collate_feature_batch([short_item], gpt.stop_text_token, gpt.stop_mel_token)
    b_pair = collate_feature_batch([short_item, long_item], gpt.stop_text_token, gpt.stop_mel_token)

    with torch.no_grad():
        res_alone = compute_gpt_training_loss(gpt, b_alone, return_logits=True)
        res_pair = compute_gpt_training_loss(gpt, b_pair, return_logits=True)

        mel_alone = F.cross_entropy(res_alone["mel_logits"], res_alone["mel_targets"], ignore_index=-100)
        mel_pair0 = F.cross_entropy(
            res_pair["mel_logits"][0:1], res_pair["mel_targets"][0:1], ignore_index=-100
        )
        txt_alone = F.cross_entropy(res_alone["text_logits"], res_alone["text_targets"], ignore_index=-100)
        txt_pair0 = F.cross_entropy(
            res_pair["text_logits"][0:1], res_pair["text_targets"][0:1], ignore_index=-100
        )

    assert torch.allclose(mel_alone, mel_pair0, atol=1e-5)
    assert torch.allclose(txt_alone, txt_pair0, atol=1e-5)


def test_compute_gpt_training_loss_matches_inference_model_step0():
    torch.manual_seed(7)
    gpt = _tiny_gpt()
    gpt.post_init_gpt2_config(kv_cache=True)
    gpt.eval()

    item = _fake_item(text_len=8, mel_len=12, w2v_len=10)
    batch = collate_feature_batch([item], gpt.stop_text_token, gpt.stop_mel_token)

    with torch.no_grad():
        res = compute_gpt_training_loss(gpt, batch, return_logits=True)
        trn_step0_logits = res["mel_logits"][0, :, 0]

        spk_cond = gpt.spk_emb_proj(batch["campplus_emb"]).unsqueeze(1)
        emo_ori = gpt.get_emo_conditioning(batch["w2v_feat"].transpose(1, 2), batch["w2v_lengths"])
        emo_vec = gpt.emo_layer(gpt.emovec_layer(emo_ori))
        conds = torch.cat((spk_cond + emo_vec.unsqueeze(1), torch.zeros(1, 2, gpt.model_dim)), dim=1)

        fake_ids, prefix_emb, inf_mask = gpt.prepare_gpt_inputs(
            conds, batch["text_tokens"], batch["lang_ids"]
        )
        gpt.inference_model.store_mel_emb(prefix_emb)
        inf_out = gpt.inference_model(input_ids=fake_ids, attention_mask=inf_mask, return_dict=True)
        inf_step0_logits = inf_out.logits[0, -1]

    max_diff = (inf_step0_logits - trn_step0_logits).abs().max().item()
    assert max_diff < 1e-5


def test_compute_gpt_training_loss_bf16_and_gradient_checkpointing_finite_grads():
    torch.manual_seed(9)
    gpt = _tiny_gpt(checkpointing=True)
    gpt.train()

    batch = collate_feature_batch(
        [_fake_item(5, 8, 8), _fake_item(28, 35, 10)],
        stop_text_token=gpt.stop_text_token,
        stop_mel_token=gpt.stop_mel_token,
    )
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    for name, param in gpt.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


def test_freeze_conditioning_modules_keeps_weights_bit_exact_after_step():
    torch.manual_seed(11)
    gpt = _tiny_gpt()
    gpt.train()
    stats = freeze_conditioning_modules(gpt)
    assert stats["frozen_modules"] == len(CONDITIONING_MODULE_NAMES)
    assert stats["frozen_params"] > 0
    assert 0 < stats["trainable_params"] < stats["total_params"]

    snapshots = {}
    for mod_name in CONDITIONING_MODULE_NAMES:
        mod = getattr(gpt, mod_name)
        assert not mod.training
        for p_name, param in mod.named_parameters():
            snapshots[f"{mod_name}.{p_name}"] = param.detach().clone()

    trainable = [p for p in gpt.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-2)
    batch = collate_feature_batch(
        [_fake_item(6, 10, 8), _fake_item(4, 7, 6)],
        stop_text_token=gpt.stop_text_token,
        stop_mel_token=gpt.stop_mel_token,
    )
    losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)
    losses["loss"].backward()
    optimizer.step()

    for mod_name in CONDITIONING_MODULE_NAMES:
        mod = getattr(gpt, mod_name)
        assert not mod.training
        for p_name, param in mod.named_parameters():
            assert param.grad is None
            assert torch.equal(param.detach(), snapshots[f"{mod_name}.{p_name}"])

    assert gpt.lang_embedding.weight.grad is not None
    assert gpt.lang_embedding.weight.grad.abs().sum().item() > 0.0
    assert gpt.text_embedding.weight.grad is not None
    assert gpt.mel_head.weight.grad is not None


def test_precomputed_emo_vec_matches_live_w2v_loss():
    torch.manual_seed(12)
    gpt = _tiny_gpt()
    gpt.eval()

    raw_items = [_fake_item(5, 9, 8), _fake_item(7, 11, 10)]
    emo_items = []
    with torch.no_grad():
        for item in raw_items:
            w = item["w2v_feat"].unsqueeze(0)
            w_len = torch.tensor([w.shape[1]], dtype=torch.long)
            emo_vec = gpt.get_emovec(w, w_len).squeeze(0)
            emo_items.append(
                {
                    "text_tokens": item["text_tokens"],
                    "mel_codes": item["mel_codes"],
                    "campplus_emb": item["campplus_emb"],
                    "emo_vec": emo_vec,
                    "lang_id": item["lang_id"],
                }
            )

    b_raw = collate_feature_batch(raw_items, gpt.stop_text_token, gpt.stop_mel_token)
    b_emo = collate_feature_batch(emo_items, gpt.stop_text_token, gpt.stop_mel_token)

    with torch.no_grad():
        loss_raw = compute_gpt_training_loss(gpt, b_raw, text_loss_weight=0.01)
        loss_emo = compute_gpt_training_loss(gpt, b_emo, text_loss_weight=0.01)

    for key in ("loss", "mel_loss", "text_loss"):
        assert torch.allclose(loss_raw[key], loss_emo[key], atol=1e-5)


def test_sharded_feature_dataset_round_trip_and_lru_cache(tmp_path: Path):
    torch.manual_seed(13)
    gpt = _tiny_gpt()
    compact_items = []
    for idx in range(5):
        compact_items.append(
            {
                "id": f"utt_{idx}",
                "text_tokens": torch.randint(2, 100, (4 + idx,), dtype=torch.int32),
                "mel_codes": torch.randint(0, 200, (6 + idx,), dtype=torch.int16),
                "campplus_emb": torch.randn(192).half(),
                "emo_vec": torch.randn(gpt.model_dim).half(),
                "lang_id": lang_to_token("km"),
            }
        )

    manifest_path = save_feature_shards(compact_items, tmp_path, split="train", shard_size=2)
    assert manifest_path.name == "train_shards.json"
    assert resolve_feature_index(tmp_path, "train") == manifest_path
    assert resolve_feature_index(tmp_path, "missing") is None

    ds = KhmerFeatureDataset(manifest_path, max_cached_shards=2)
    assert len(ds) == 5

    fetched = [ds[i] for i in (4, 0, 2, 1, 3)]
    assert [item["id"] for item in fetched] == ["utt_4", "utt_0", "utt_2", "utt_1", "utt_3"]

    batch = collate_feature_batch(fetched, gpt.stop_text_token, gpt.stop_mel_token)
    assert batch["emo_vec"].shape == (5, gpt.model_dim)
    assert batch["emo_vec"].dtype == torch.float32
    losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)
    assert torch.isfinite(losses["loss"])


def test_cli_v2_flags_defaults_and_overrides():
    parser = build_parser()

    ext_def = parser.parse_args(["extract"])
    assert ext_def.precompute_emo_vec is True
    assert ext_def.shard_size == 2000

    ext_ovr = parser.parse_args(["extract", "--no-precompute-emo-vec", "--shard-size", "0"])
    assert ext_ovr.precompute_emo_vec is False
    assert ext_ovr.shard_size == 0

    trn_def = parser.parse_args(["train"])
    assert trn_def.freeze_conditioning is True

    trn_ovr = parser.parse_args(["train", "--no-freeze-conditioning"])
    assert trn_ovr.freeze_conditioning is False


def test_replay_mixed_dataset_ratio_and_epoch_resampling():
    primary = [{"lang": "km", "idx": i} for i in range(8)]
    replay = [{"lang": "zh", "idx": i} for i in range(6)]
    mixed = ReplayMixedDataset(primary, replay, replay_ratio=0.2, seed=42)
    assert len(mixed) == 10
    assert mixed.replay_count == 2
    assert [mixed[i]["lang"] for i in range(8)] == ["km"] * 8
    assert [mixed[i]["lang"] for i in range(8, 10)] == ["zh", "zh"]

    epoch1 = [mixed[8]["idx"], mixed[9]["idx"]]
    mixed.set_epoch(2)
    epoch2 = [mixed[8]["idx"], mixed[9]["idx"]]
    mixed.set_epoch(1)
    assert [mixed[8]["idx"], mixed[9]["idx"]] == epoch1
    assert epoch1 != epoch2 or len(set(epoch1)) == 2


def test_evaluate_reports_per_language_val_loss():
    torch.manual_seed(14)
    gpt = _tiny_gpt()
    freeze_conditioning_modules(gpt)

    km_item = _fake_item(6, 10, 8)
    zh_item = _fake_item(5, 9, 8)
    zh_item["lang_id"] = lang_to_token("zh")
    loader = DataLoader(
        [km_item, zh_item],
        batch_size=2,
        shuffle=False,
        collate_fn=lambda b: collate_feature_batch(b, gpt.stop_text_token, gpt.stop_mel_token),
    )

    metrics = _evaluate(gpt, loader, text_loss_weight=0.01, use_bf16=False, device="cpu", freeze_conditioning=True)
    assert metrics["loss"] > 0.0
    assert "by_lang" in metrics
    assert set(metrics["by_lang"].keys()) == {"km", "zh"}
    assert metrics["by_lang"]["km"] > 0.0
    assert metrics["by_lang"]["zh"] > 0.0
    for mod_name in CONDITIONING_MODULE_NAMES:
        assert not getattr(gpt, mod_name).training


def test_training_state_save_and_resume_round_trip(tmp_path: Path):
    torch.manual_seed(15)
    gpt_src = _tiny_gpt()
    opt_src = torch.optim.AdamW(gpt_src.parameters(), lr=1e-3)
    sched_src = torch.optim.lr_scheduler.LambdaLR(opt_src, lambda s: 0.5 if s > 0 else 1.0)

    batch = collate_feature_batch(
        [_fake_item(5, 8, 7)],
        stop_text_token=gpt_src.stop_text_token,
        stop_mel_token=gpt_src.stop_mel_token,
    )
    for _ in range(2):
        opt_src.zero_grad()
        compute_gpt_training_loss(gpt_src, batch)["loss"].backward()
        opt_src.step()
        sched_src.step()

    state_path = tmp_path / "train_state.pt"
    save_training_state(
        state_path,
        gpt_src,
        opt_src,
        sched_src,
        epoch=3,
        global_step=42,
        best_val_loss=3.25,
    )
    assert state_path.exists()
    assert not state_path.with_suffix(".pt.tmp").exists()

    gpt_dst = _tiny_gpt()
    opt_dst = torch.optim.AdamW(gpt_dst.parameters(), lr=1e-3)
    sched_dst = torch.optim.lr_scheduler.LambdaLR(opt_dst, lambda s: 0.5 if s > 0 else 1.0)
    resumed = load_training_state(state_path, gpt_dst, opt_dst, sched_dst)

    assert resumed["epoch"] == 3
    assert resumed["global_step"] == 42
    assert resumed["best_val_loss"] == 3.25
    assert sched_dst.get_last_lr() == sched_src.get_last_lr()
    for key, src_t in gpt_src.state_dict().items():
        assert torch.equal(src_t, gpt_dst.state_dict()[key])


def test_cli_replay_and_resume_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "train",
            "--replay-features-dir",
            "r1",
            "r2",
            "--replay-ratio",
            "0.15",
            "--resume-state",
            "s.pt",
            "--save-every-steps",
            "500",
            "--seed",
            "7",
        ]
    )
    assert args.replay_features_dir == [Path("r1"), Path("r2")]
    assert args.replay_ratio == 0.15
    assert args.resume_state == Path("s.pt")
    assert args.save_every_steps == 500
    assert args.seed == 7
