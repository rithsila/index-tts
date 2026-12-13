"""Stage A (--train-only new-text-rows) and LoRA text_head for the Khmer v3 tokenizer."""

import pytest
import torch

from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils.tokenizer import lang_to_token
from tools.finetune_khmer_gpt import (
    TEXT_ROW_PARAM_NAMES,
    NewTextRowsGuard,
    apply_lora_to_gpt,
    build_parser,
    collate_feature_batch,
    compute_gpt_training_loss,
)

FIRST, END = 100, 120  # tiny model: number_text_tokens=128, "new" rows 100..119


def _tiny_gpt() -> UnifiedVoice:
    # Same tiny model as tests/test_finetune_khmer_gpt.py
    return UnifiedVoice(
        layers=2, model_dim=64, heads=2, max_text_tokens=32, max_mel_tokens=64,
        max_conditioning_inputs=1, number_text_tokens=128, start_text_token=0,
        stop_text_token=1, number_mel_codes=256, start_mel_token=254, stop_mel_token=255,
        checkpointing=False, spk_cond_mode="campplus",
        emo_condition_module={
            "output_size": 64, "linear_units": 128, "attention_heads": 2,
            "num_blocks": 1, "input_layer": "linear", "perceiver_mult": 2,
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


def _item_with_new_ids(text_len, mel_len, w2v_len):
    item = _fake_item(text_len, mel_len, w2v_len)
    item["text_tokens"] = torch.randint(FIRST, END, (text_len,), dtype=torch.long)
    return item


def _train_steps(gpt, guard, steps=3):
    params = [p for p in gpt.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
    for _ in range(steps):
        batch = collate_feature_batch(
            [_item_with_new_ids(6, 10, 8), _fake_item(4, 7, 6)],
            stop_text_token=gpt.stop_text_token,
            stop_mel_token=gpt.stop_mel_token,
        )
        loss = compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        guard.restore()
        opt.zero_grad(set_to_none=True)


def test_only_new_rows_change():
    torch.manual_seed(0)
    gpt = _tiny_gpt()
    gpt.train()
    before = {n: p.detach().clone() for n, p in gpt.named_parameters()}

    guard = NewTextRowsGuard(gpt, FIRST, END)
    trainable = {n for n, p in gpt.named_parameters() if p.requires_grad}
    assert trainable == set(TEXT_ROW_PARAM_NAMES)

    _train_steps(gpt, guard)
    after = dict(gpt.named_parameters())

    for name in TEXT_ROW_PARAM_NAMES:
        old, new = before[name], after[name].detach()
        assert torch.equal(new[:FIRST], old[:FIRST]), f"{name} old rows changed"
        assert torch.equal(new[END:], old[END:]), f"{name} tail rows changed"
        assert not torch.equal(new[FIRST:END], old[FIRST:END]), f"{name} new rows did not learn"
    for name, old in before.items():
        if name not in TEXT_ROW_PARAM_NAMES:
            assert torch.equal(after[name].detach(), old), f"{name} changed"


def test_grad_mask_zeroes_old_rows():
    torch.manual_seed(1)
    gpt = _tiny_gpt()
    gpt.train()
    guard = NewTextRowsGuard(gpt, FIRST, END)
    batch = collate_feature_batch(
        [_fake_item(6, 10, 8)],  # only old ids 2..99
        stop_text_token=gpt.stop_text_token,
        stop_mel_token=gpt.stop_mel_token,
    )
    compute_gpt_training_loss(gpt, batch, text_loss_weight=0.01)["loss"].backward()
    for p in guard.params:
        assert p.grad is not None
        assert torch.count_nonzero(p.grad[:FIRST]) == 0
        assert torch.count_nonzero(p.grad[END:]) == 0
    head_bias = dict(gpt.named_parameters())["text_head.bias"]
    assert torch.count_nonzero(head_bias.grad[FIRST:END]) > 0  # softmax still trains new rows


def test_guard_rejects_bad_range():
    gpt = _tiny_gpt()
    with pytest.raises(ValueError):
        NewTextRowsGuard(gpt, 120, 100)
    with pytest.raises(ValueError):
        NewTextRowsGuard(gpt, 100, 500)


def test_lora_text_head_flag():
    gpt = _tiny_gpt()
    apply_lora_to_gpt(gpt, r=4, alpha=8.0, dropout=0.0)
    assert not gpt.text_head.weight.requires_grad  # default unchanged

    gpt2 = _tiny_gpt()
    apply_lora_to_gpt(gpt2, r=4, alpha=8.0, dropout=0.0, train_text_head=True)
    assert gpt2.text_head.weight.requires_grad and gpt2.text_head.bias.requires_grad


def test_parser_train_only():
    args = build_parser().parse_args(["train", "--train-only", "new-text-rows"])
    assert args.train_only == "new-text-rows"
    assert build_parser().parse_args(["train"]).train_only is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--train-only", "everything"])
