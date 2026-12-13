"""Unit tests for tools/expand_khmer_vocab.py on tiny fake tensors."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("expand_khmer_vocab", ROOT / "tools" / "expand_khmer_vocab.py")
ekv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ekv)

OLD_N, NEW_N, DIM = 6, 9, 4


def _old():
    return torch.arange((OLD_N + 1) * DIM, dtype=torch.float32).view(OLD_N + 1, DIM)


INIT = {6: [2, 3], 7: [5], 8: [0, 1, 2]}


def test_old_rows_unchanged_and_extra_row_moved():
    old = _old()
    new = ekv.expand_rows(old, OLD_N, NEW_N, INIT)
    assert new.shape == (NEW_N + 1, DIM)
    assert torch.equal(new[:OLD_N], old[:OLD_N])
    assert torch.equal(new[NEW_N], old[OLD_N])


def test_new_rows_are_means():
    old = _old()
    new = ekv.expand_rows(old, OLD_N, NEW_N, INIT)
    assert torch.allclose(new[6], old[[2, 3]].mean(0))
    assert torch.allclose(new[7], old[5])
    assert torch.allclose(new[8], old[[0, 1, 2]].mean(0))
    assert torch.isfinite(new).all()


def test_bias_1d_and_bf16():
    bias = torch.arange(OLD_N + 1, dtype=torch.bfloat16)
    new = ekv.expand_rows(bias, OLD_N, NEW_N, INIT)
    assert new.dtype == torch.bfloat16
    assert new.shape == (NEW_N + 1,)
    assert new[NEW_N].item() == bias[OLD_N].item()
    assert new[6].item() == pytest.approx(2.5)


def test_errors():
    old = _old()
    with pytest.raises(ValueError):
        ekv.expand_rows(old[:-1], OLD_N, NEW_N, INIT)  # wrong row count
    with pytest.raises(ValueError):
        ekv.expand_rows(old, OLD_N, NEW_N, {6: [1], 7: [2]})  # missing rule
    with pytest.raises(ValueError):
        ekv.expand_rows(old, OLD_N, NEW_N, {6: [6], 7: [1], 8: [1]})  # extra row as source


def test_expand_state_dict_touches_only_text_keys():
    sd = {
        "text_embedding.weight": _old(),
        "text_head.weight": _old() * 2,
        "text_head.bias": torch.zeros(OLD_N + 1),
        "mel_head.weight": torch.ones(3, DIM),
    }
    out = ekv.expand_state_dict(sd, OLD_N, NEW_N, INIT)
    assert out["mel_head.weight"] is sd["mel_head.weight"]
    for k in ekv.TEXT_KEYS:
        assert out[k].shape[0] == NEW_N + 1
