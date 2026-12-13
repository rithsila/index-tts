from pathlib import Path

import pytest

from indextts.utils.km_tokens import KM_BASE_ID, NUM_KM_TOKENS

MODEL_DIR = Path(__file__).resolve().parents[1] / "checkpoints_25"
VOCAB = MODEL_DIR / "multilingual_zh_ja_yue_char_del.tiktoken"

pytestmark = pytest.mark.skipif(not VOCAB.exists(), reason="tiktoken vocab not downloaded")


@pytest.fixture(scope="module")
def toks():
    from indextts.utils.tokenizer import KhmerCharTokenizer, get_tokenizer

    old = get_tokenizer(multilingual=True, model_dir=str(MODEL_DIR))
    new = get_tokenizer(multilingual=True, model_dir=str(MODEL_DIR), khmer_char_tokens=True)
    assert not isinstance(old, KhmerCharTokenizer)
    assert isinstance(new, KhmerCharTokenizer)
    return old, new


NON_KHMER = [
    "<|zh|> 你好，欢迎使用。",
    "<|en|> Hello world, this is a test 123.",
    "<|ja|> こんにちは",
    "",
]

KHMER = [
    "<|km|> សួស្តី",
    "<|km|> ខ្ញុំស្រលាញ់ប្រទេសកម្ពុជា។",
    "<|km|> អ្នកសុខសប្បាយជាទេ? ខ្ញុំសុខសប្បាយ",
    "<|km|> ស្ត្រី និង សាស្ត្រាចារ្យ 2025",
    "<|km|> Hello សួស្តី 你好",
    "<|km|> ក\u17b4ខ",  # U+17B4 falls back to bytes
]


def test_flag_off_is_old_tokenizer(toks):
    old, _ = toks
    from indextts.utils.tokenizer import get_tokenizer

    again = get_tokenizer(multilingual=True, model_dir=str(MODEL_DIR))
    assert again is old  # same cached object, behavior unchanged


@pytest.mark.parametrize("text", NON_KHMER)
def test_non_khmer_ids_unchanged(toks, text):
    old, new = toks
    assert new.encode(text, allowed_special="all") == old.encode(text, allowed_special="all")


@pytest.mark.parametrize("text", KHMER)
def test_khmer_round_trip(toks, text):
    _, new = toks
    ids = new.encode(text, allowed_special="all")
    assert new.decode(ids) == text
    assert all(0 <= i < KM_BASE_ID + NUM_KM_TOKENS for i in ids)


def test_suostei_shorter(toks):
    old, new = toks
    text = "<|km|> សួស្តី"
    old_ids = old.encode(text, allowed_special="all")
    new_ids = new.encode(text, allowed_special="all")
    prefix = old.encode("<|km|> ", allowed_special="all")
    assert new_ids[: len(prefix)] == prefix  # space kept as its own old token
    assert len(new_ids) - len(prefix) == 5  # ស ួ ស ្ត ី
    assert len(new_ids) < len(old_ids)


def test_cluster_two_ids(toks):
    _, new = toks
    ids = new.encode("ស្ត")
    assert len(ids) == 2 and all(i >= KM_BASE_ID for i in ids)


def test_fallback_char_uses_old_ids(toks):
    old, new = toks
    ids = new.encode("\u17b4")
    assert ids == old.encode("\u17b4")
    assert all(i < KM_BASE_ID for i in ids)
