"""Tests for tools/retokenize_khmer_shards.py (uses the real tiktoken vocab)."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "checkpoints_25"
VOCAB = MODEL_DIR / "multilingual_zh_ja_yue_char_del.tiktoken"
pytestmark = pytest.mark.skipif(not VOCAB.exists(), reason="tiktoken vocab not downloaded")

_spec = importlib.util.spec_from_file_location("retok", ROOT / "tools" / "retokenize_khmer_shards.py")
retok = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(retok)


@pytest.fixture(scope="module")
def toks():
    from indextts.utils.tokenizer import get_tokenizer

    return (
        get_tokenizer(multilingual=True, model_dir=str(MODEL_DIR)),
        get_tokenizer(multilingual=True, model_dir=str(MODEL_DIR), khmer_char_tokens=True),
    )


def _item(old_tok, text, idx=0):
    return {
        "id": f"x{idx}",
        "text_tokens": torch.tensor(old_tok.encode(text, allowed_special="all"), dtype=torch.int32),
        "mel_codes": torch.arange(10, dtype=torch.int16),
        "lang_id": 0,
    }


def test_khmer_shorter_and_audio_untouched(toks):
    old, new = toks
    items = [_item(old, "<|km|> សួស្តី ខ្ញុំស្រលាញ់ប្រទេសកម្ពុជា", 0), _item(old, "<|zh|> 你好世界", 1)]
    out, st = retok.retokenize_items(items, old, new, 600)
    assert st["items"] == 2 and st["khmer_items"] == 1
    assert st["new_tokens"] < st["old_tokens"]
    assert out[0]["text_tokens"].dtype == torch.int32
    assert new.decode(out[0]["text_tokens"].tolist()) == "<|km|> សួស្តី ខ្ញុំស្រលាញ់ប្រទេសកម្ពុជា"
    assert out[0]["mel_codes"] is items[0]["mel_codes"]
    assert torch.equal(out[1]["text_tokens"], items[1]["text_tokens"])  # zh unchanged
    assert items[0]["text_tokens"].numel() > out[0]["text_tokens"].numel()  # input not modified


def test_too_long_fails(toks):
    old, new = toks
    with pytest.raises(retok.RetokenizeError, match="max_text_tokens"):
        retok.retokenize_items([_item(old, "<|km|> សួស្តី")], old, new, 3)


def test_missing_prefix_fails(toks):
    old, new = toks
    with pytest.raises(retok.RetokenizeError, match="prefix"):
        retok.retokenize_items([_item(old, "សួស្តី")], old, new, 600)
