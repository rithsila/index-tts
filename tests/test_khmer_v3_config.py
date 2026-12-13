"""Khmer v3 config + flag wiring. Non-GPU, never imports webui.py."""

import ast
from pathlib import Path

import pytest

from indextts.utils.km_tokens import KM_BASE_ID, NUM_KM_TOKENS

ROOT = Path(__file__).resolve().parents[1]
V3_CFG = ROOT / "checkpoints_25" / "config_khmer_v3.yaml"
BASE_CFG = ROOT / "checkpoints_25" / "config.yaml"


@pytest.mark.skipif(not V3_CFG.exists(), reason="v3 config not present")
def test_v3_config_values():
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(V3_CFG)
    assert cfg.gpt.khmer_char_tokens is True
    assert cfg.gpt.number_text_tokens == KM_BASE_ID + NUM_KM_TOKENS == 60636
    assert cfg.gpt_checkpoint.startswith("khmer_v3/")


@pytest.mark.skipif(not (V3_CFG.exists() and BASE_CFG.exists()), reason="configs not present")
def test_v3_config_only_changes_vocab():
    from omegaconf import OmegaConf

    base = OmegaConf.to_container(OmegaConf.load(BASE_CFG))
    v3 = OmegaConf.to_container(OmegaConf.load(V3_CFG))
    for cfg in (base, v3):
        cfg["gpt"].pop("number_text_tokens")
        cfg["gpt"].pop("khmer_char_tokens", None)
        cfg.pop("gpt_checkpoint")
    assert base == v3


def _get_tokenizer_calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "get_tokenizer":
            calls.append({kw.arg for kw in node.keywords})
    return calls


@pytest.mark.parametrize("rel", ["indextts/infer_v2_5.py", "tools/finetune_khmer_gpt.py"])
def test_get_tokenizer_passes_flag(rel):
    calls = _get_tokenizer_calls(ROOT / rel)
    assert calls, f"no get_tokenizer call in {rel}"
    assert all("khmer_char_tokens" in kws for kws in calls)


def test_unified_voice_rejects_small_vocab():
    from indextts.gpt.model_v2 import UnifiedVoice

    with pytest.raises(ValueError, match="khmer_char_tokens"):
        UnifiedVoice(number_text_tokens=60509, khmer_char_tokens=True)
