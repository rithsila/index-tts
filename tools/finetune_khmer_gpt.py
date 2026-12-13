#!/usr/bin/env python3
"""Extract frozen features and fine-tune IndexTTS-2.5 GPT for Khmer (km)."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import OrderedDict
import contextlib
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

import librosa
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torchaudio
from tqdm import tqdm
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
from transformers.pytorch_utils import Conv1D

from indextts.codec.models import EnhancedCodec
from indextts.gpt.model_v2 import UnifiedVoice
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.tokenizer import LANGUAGE_DICT, get_tokenizer, lang_to_token


LANG_ID_TO_NAME: Dict[int, str] = {v: k for k, v in LANGUAGE_DICT.items()}


CONDITIONING_MODULE_NAMES: Tuple[str, ...] = (
    "spk_emb_proj",
    "emo_conditioning_encoder",
    "emo_perceiver_encoder",
    "emovec_layer",
    "emo_layer",
)


def set_conditioning_eval(gpt: UnifiedVoice) -> None:
    """Keep speaker projection and emotion conditioning modules in eval mode."""
    for name in CONDITIONING_MODULE_NAMES:
        mod = getattr(gpt, name, None)
        if mod is not None:
            mod.eval()


def freeze_conditioning_modules(gpt: UnifiedVoice) -> Dict[str, int]:
    """Freeze speaker projection and emotion conditioning layers and lock eval mode."""
    frozen_modules = 0
    frozen_params = 0
    for name in CONDITIONING_MODULE_NAMES:
        mod = getattr(gpt, name, None)
        if mod is not None:
            mod.eval()
            frozen_modules += 1
            for param in mod.parameters():
                param.requires_grad = False
                frozen_params += param.numel()
    total_params = sum(p.numel() for p in gpt.parameters())
    trainable_params = sum(p.numel() for p in gpt.parameters() if p.requires_grad)
    return {
        "frozen_modules": frozen_modules,
        "frozen_params": frozen_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def resolve_feature_index(features_dir: Path, split: str) -> Optional[Path]:
    """Resolve sharded JSON manifest first, falling back to legacy JSONL index."""
    features_dir = Path(features_dir)
    for name in (f"{split}_shards.json", f"{split}_index.jsonl"):
        candidate = features_dir / name
        if candidate.exists():
            return candidate
    return None


def _write_shard_file(
    chunk: List[Dict[str, Any]],
    features_dir: Path,
    split: str,
    shard_idx: int,
) -> Dict[str, Any]:
    shards_dir = features_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    rel = Path("shards") / f"{split}_{shard_idx:04d}.pt"
    torch.save(chunk, features_dir / rel)
    return {"path": rel.as_posix(), "count": len(chunk)}


def _write_shard_manifest(
    shard_entries: List[Dict[str, Any]],
    features_dir: Path,
    split: str,
) -> Path:
    manifest_path = Path(features_dir) / f"{split}_shards.json"
    total_items = sum(int(entry["count"]) for entry in shard_entries)
    manifest = {
        "format": "sharded_v1",
        "split": split,
        "total_items": total_items,
        "shards": shard_entries,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path


def save_feature_shards(
    items: List[Dict[str, Any]],
    features_dir: Path,
    split: str,
    shard_size: int = 2000,
) -> Path:
    """Pack feature dicts into shard files and write a JSON shard manifest."""
    if shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {shard_size}")
    features_dir = Path(features_dir)
    shard_entries: List[Dict[str, Any]] = []
    for shard_idx, start in enumerate(range(0, len(items), shard_size)):
        chunk = items[start : start + shard_size]
        shard_entries.append(_write_shard_file(chunk, features_dir, split, shard_idx))
    return _write_shard_manifest(shard_entries, features_dir, split)


class KhmerFeatureDataset(Dataset):
    """Dataset of pre-extracted features from legacy JSONL or sharded JSON manifests."""

    def __init__(self, index_path: Path, max_cached_shards: int = 32):
        self.index_path = Path(index_path)
        self.base_dir = self.index_path.parent
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._shard_cache: "OrderedDict[int, List[Dict[str, Any]]]" = OrderedDict()

        if self.index_path.suffix == ".json":
            manifest = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.is_sharded = True
            self.shards: List[Dict[str, Any]] = list(manifest.get("shards", []))
            self._cum_counts: List[int] = []
            running = 0
            for shard in self.shards:
                running += int(shard["count"])
                self._cum_counts.append(running)
            self.total_items = running
            self.records = []
        else:
            self.is_sharded = False
            self.shards = []
            self._cum_counts = []
            self.records = [
                json.loads(line)
                for line in self.index_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.total_items = len(self.records)

    def __len__(self) -> int:
        return self.total_items

    def _load_shard(self, shard_idx: int) -> List[Dict[str, Any]]:
        if shard_idx in self._shard_cache:
            self._shard_cache.move_to_end(shard_idx)
            return self._shard_cache[shard_idx]
        shard_path = Path(self.shards[shard_idx]["path"])
        if not shard_path.is_absolute():
            shard_path = self.base_dir / shard_path
        items = torch.load(shard_path, map_location="cpu", weights_only=True)
        self._shard_cache[shard_idx] = items
        while len(self._shard_cache) > self.max_cached_shards:
            self._shard_cache.popitem(last=False)
        return items

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if idx < 0:
            idx += self.total_items
        if idx < 0 or idx >= self.total_items:
            raise IndexError(f"Index {idx} out of range for dataset of size {self.total_items}")

        if self.is_sharded:
            shard_idx = bisect_right(self._cum_counts, idx)
            prev_total = self._cum_counts[shard_idx - 1] if shard_idx > 0 else 0
            local_idx = idx - prev_total
            return self._load_shard(shard_idx)[local_idx]

        rec = self.records[idx]
        feat_path = Path(rec["feature_path"])
        if not feat_path.is_absolute():
            feat_path = self.base_dir / feat_path
        return torch.load(feat_path, map_location="cpu", weights_only=True)


class ReplayMixedDataset(Dataset):
    """Mixes a primary dataset with a sampled fraction of replay data per epoch."""

    def __init__(
        self,
        primary_ds: Dataset,
        replay_ds: Dataset,
        replay_ratio: float = 0.2,
        seed: int = 42,
    ):
        if not (0.0 <= replay_ratio < 1.0):
            raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")
        self.primary_ds = primary_ds
        self.replay_ds = replay_ds
        self.replay_ratio = float(replay_ratio)
        self.seed = int(seed)
        if self.replay_ratio == 0.0 or len(self.primary_ds) == 0 or len(self.replay_ds) == 0:
            self.replay_count = 0
        else:
            self.replay_count = max(
                1,
                int(round(len(self.primary_ds) * self.replay_ratio / (1.0 - self.replay_ratio))),
            )
        self._replay_indices: List[int] = []
        self.set_epoch(1)

    def set_epoch(self, epoch: int) -> None:
        """Deterministically resample replay indices for the given 1-based epoch."""
        if self.replay_count == 0:
            self._replay_indices = []
            return
        rng = random.Random(self.seed + int(epoch))
        pool_size = len(self.replay_ds)
        if self.replay_count <= pool_size:
            self._replay_indices = rng.sample(range(pool_size), self.replay_count)
        else:
            indices: List[int] = []
            base = list(range(pool_size))
            while len(indices) < self.replay_count:
                rng.shuffle(base)
                indices.extend(base)
            self._replay_indices = indices[: self.replay_count]

    def __len__(self) -> int:
        return len(self.primary_ds) + self.replay_count

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        primary_len = len(self.primary_ds)
        if idx < primary_len:
            return self.primary_ds[idx]
        return self.replay_ds[self._replay_indices[idx - primary_len]]


def collate_feature_batch(
    batch: List[Dict[str, Any]],
    stop_text_token: int,
    stop_mel_token: int,
) -> Dict[str, torch.Tensor]:
    """Pad variable-length text, mel codes, and conditioning features into a batch dict."""
    bsz = len(batch)
    has_emo_vec = all("emo_vec" in item for item in batch)
    has_w2v = all("w2v_feat" in item for item in batch)
    if not has_emo_vec and not has_w2v:
        raise ValueError(
            "Cannot mix precomputed emo_vec items and raw w2v_feat items in the same batch."
        )

    max_text = max(item["text_tokens"].numel() for item in batch)
    max_mel = max(item["mel_codes"].numel() for item in batch)
    camp_dim = batch[0]["campplus_emb"].numel()

    text_tokens = torch.full((bsz, max_text), stop_text_token, dtype=torch.long)
    text_lengths = torch.zeros(bsz, dtype=torch.long)
    mel_codes = torch.full((bsz, max_mel), stop_mel_token, dtype=torch.long)
    mel_lengths = torch.zeros(bsz, dtype=torch.long)
    campplus_emb = torch.zeros((bsz, camp_dim), dtype=torch.float32)
    lang_ids = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["text_tokens"].long().view(-1)
        m = item["mel_codes"].long().view(-1)
        text_tokens[i, : t.numel()] = t
        text_lengths[i] = t.numel()
        mel_codes[i, : m.numel()] = m
        mel_lengths[i] = m.numel()
        campplus_emb[i] = item["campplus_emb"].float().view(-1)
        lang_ids[i] = int(item["lang_id"])

    out: Dict[str, torch.Tensor] = {
        "text_tokens": text_tokens,
        "text_lengths": text_lengths,
        "mel_codes": mel_codes,
        "mel_lengths": mel_lengths,
        "campplus_emb": campplus_emb,
        "lang_ids": lang_ids,
    }
    if has_emo_vec:
        out["emo_vec"] = torch.stack(
            [item["emo_vec"].float().view(-1) for item in batch], dim=0
        )
    else:
        max_w2v = max(item["w2v_feat"].shape[0] for item in batch)
        w2v_dim = batch[0]["w2v_feat"].shape[1]
        w2v_feat = torch.zeros((bsz, max_w2v, w2v_dim), dtype=torch.float32)
        w2v_lengths = torch.zeros(bsz, dtype=torch.long)
        for i, item in enumerate(batch):
            w = item["w2v_feat"].float()
            w2v_feat[i, : w.shape[0]] = w
            w2v_lengths[i] = w.shape[0]
        out["w2v_feat"] = w2v_feat
        out["w2v_lengths"] = w2v_lengths
    return out


def compute_gpt_training_loss(
    gpt: UnifiedVoice,
    batch: Dict[str, torch.Tensor],
    text_loss_weight: float = 0.01,
    return_logits: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute masked text + mel cross-entropy loss matching UnifiedVoice inference layout."""
    device = next(gpt.parameters()).device

    campplus_emb = batch["campplus_emb"].to(device)
    lang_ids = batch["lang_ids"].to(device)

    text_inputs = batch["text_tokens"][:, : gpt.max_text_tokens].to(device)
    text_lengths = batch["text_lengths"].to(device).clamp(max=gpt.max_text_tokens)
    mel_codes = batch["mel_codes"][:, : gpt.max_mel_tokens].to(device)
    mel_lengths = batch["mel_lengths"].to(device).clamp(max=gpt.max_mel_tokens)

    spk_cond = gpt.spk_emb_proj(campplus_emb)
    if spk_cond.ndim != 3:
        spk_cond = spk_cond.unsqueeze(1)

    if batch.get("emo_vec") is not None:
        emo_vec = batch["emo_vec"].to(device=device, dtype=spk_cond.dtype)
    else:
        w2v_feat = batch["w2v_feat"].to(device)
        w2v_lengths = batch["w2v_lengths"].to(device)
        emo_vec = gpt.get_emovec(w2v_feat, w2v_lengths)
    conds = torch.cat(
        (
            spk_cond + emo_vec.unsqueeze(1),
            torch.zeros(
                spk_cond.size(0),
                2,
                spk_cond.size(2),
                device=device,
                dtype=spk_cond.dtype,
            ),
        ),
        dim=1,
    )

    bsz = text_inputs.size(0)
    dim = gpt.model_dim
    cond_len = conds.size(1)
    max_text_len = int(text_lengths.max().item())
    max_mel_len = int(mel_lengths.max().item())
    prefix_len = cond_len + max_text_len + 2
    mel_seq_len = max_mel_len + 2

    start_text_tok = torch.tensor([gpt.start_text_token], device=device, dtype=torch.long)
    stop_text_tok = torch.tensor([gpt.stop_text_token], device=device, dtype=torch.long)
    start_mel_tok = torch.tensor([gpt.start_mel_token], device=device, dtype=torch.long)
    stop_mel_tok = torch.tensor([gpt.stop_mel_token], device=device, dtype=torch.long)
    use_lang_emb = getattr(gpt, "spk_cond_mode", None) == "campplus" and hasattr(gpt, "lang_embedding")

    emb_rows: List[torch.Tensor] = []
    mask_rows: List[torch.Tensor] = []
    text_targets = torch.full((bsz, max_text_len + 2), -100, device=device, dtype=torch.long)
    mel_targets = torch.full((bsz, mel_seq_len), -100, device=device, dtype=torch.long)

    for i in range(bsz):
        t_len = int(text_lengths[i].item())
        m_len = int(mel_lengths[i].item())
        left_pad = max_text_len - t_len
        right_pad = max_mel_len - m_len

        t_valid = text_inputs[i, :t_len]
        t_in = torch.cat((start_text_tok, t_valid, stop_text_tok), dim=0)
        t_pos = torch.arange(0, t_len + 2, device=device)
        t_emb = gpt.text_embedding(t_in) + gpt.text_pos_embedding.emb(t_pos)
        if use_lang_emb:
            t_emb = t_emb + gpt.lang_embedding(lang_ids[i])

        m_valid = mel_codes[i, :m_len]
        m_in = torch.cat((start_mel_tok, m_valid, stop_mel_tok), dim=0)
        m_pos = torch.arange(0, m_len + 2, device=device)
        m_emb = gpt.mel_embedding(m_in) + gpt.mel_pos_embedding.emb(m_pos)

        parts = []
        if left_pad > 0:
            parts.append(torch.zeros((left_pad, dim), device=device, dtype=conds.dtype))
        parts.append(conds[i])
        parts.append(t_emb.to(conds.dtype))
        parts.append(m_emb.to(conds.dtype))
        if right_pad > 0:
            parts.append(torch.zeros((right_pad, dim), device=device, dtype=conds.dtype))
        emb_rows.append(torch.cat(parts, dim=0))

        row_mask = torch.zeros(prefix_len + mel_seq_len, device=device, dtype=torch.long)
        row_mask[left_pad : prefix_len + m_len + 2] = 1
        mask_rows.append(row_mask)

        text_targets[i, left_pad : left_pad + t_len + 1] = torch.cat((t_valid, stop_text_tok), dim=0)
        mel_targets[i, : m_len + 1] = torch.cat((m_valid, stop_mel_tok), dim=0)

    emb = torch.stack(emb_rows, dim=0)
    attn_mask = torch.stack(mask_rows, dim=0)

    gpt_out = gpt.gpt(inputs_embeds=emb, attention_mask=attn_mask, return_dict=True)
    enc = gpt.final_norm(gpt_out.last_hidden_state)

    text_logits = gpt.text_head(enc[:, cond_len:prefix_len]).permute(0, 2, 1)
    mel_logits = gpt.mel_head(enc[:, prefix_len:]).permute(0, 2, 1)

    text_loss = F.cross_entropy(text_logits.float(), text_targets, ignore_index=-100)
    mel_loss = F.cross_entropy(mel_logits.float(), mel_targets, ignore_index=-100)
    total_loss = mel_loss + text_loss_weight * text_loss

    result = {
        "loss": total_loss,
        "mel_loss": mel_loss,
        "text_loss": text_loss,
    }
    if return_logits:
        result["text_logits"] = text_logits
        result["mel_logits"] = mel_logits
        result["text_targets"] = text_targets
        result["mel_targets"] = mel_targets
    return result


class LoRAConv1D(nn.Module):
    """Low-rank adapter wrapping a frozen HuggingFace GPT-2 Conv1D layer."""

    def __init__(self, base: Conv1D, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad = False

        in_features, out_features = base.weight.shape
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(r, in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, r, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + delta

    def merged_weight(self) -> torch.Tensor:
        delta_t = (self.lora_B.data @ self.lora_A.data).t() * self.scaling
        return (self.base.weight.data + delta_t).to(self.base.weight.dtype)


def _replace_conv1d_with_lora(
    module: nn.Module,
    r: int,
    alpha: float,
    dropout: float,
    target_modules: Tuple[str, ...],
) -> int:
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, Conv1D) and child_name in target_modules:
            setattr(module, child_name, LoRAConv1D(child, r=r, alpha=alpha, dropout=dropout))
            replaced += 1
        elif not isinstance(child, LoRAConv1D):
            replaced += _replace_conv1d_with_lora(child, r, alpha, dropout, target_modules)
    return replaced


TEXT_ROW_PARAM_NAMES: Tuple[str, ...] = (
    "text_embedding.weight",
    "text_head.weight",
    "text_head.bias",
)


class NewTextRowsGuard:
    """Stage A for the Khmer v3 tokenizer: only new text rows may learn.

    - Freezes every parameter except text_embedding.weight, text_head.weight
      and text_head.bias.
    - A gradient hook zeroes grads of old rows, so clip_grad_norm only sees
      the new rows.
    - ``restore()`` copies the old rows back after each optimizer step, so
      weight decay / Adam can never change them (bit-exact).
    """

    def __init__(self, gpt: nn.Module, first_new: int, end_new: int):
        if not 0 < first_new < end_new:
            raise ValueError(f"bad new row range [{first_new}, {end_new})")
        params = dict(gpt.named_parameters())
        missing = [n for n in TEXT_ROW_PARAM_NAMES if n not in params]
        if missing:
            raise KeyError(f"missing params for new-text-rows: {missing}")
        for param in gpt.parameters():
            param.requires_grad = False

        self.first_new = first_new
        self.end_new = end_new
        self.params: List[nn.Parameter] = []
        self.snapshots: List[torch.Tensor] = []
        self._hooks = []
        for name in TEXT_ROW_PARAM_NAMES:
            p = params[name]
            if p.shape[0] < end_new:
                raise ValueError(f"{name} has {p.shape[0]} rows, need >= {end_new}")
            p.requires_grad = True
            self.params.append(p)
            self.snapshots.append(p.detach().clone())
            self._hooks.append(p.register_hook(self._mask_grad))

    def _mask_grad(self, grad: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(grad)
        mask[self.first_new : self.end_new] = 1
        return grad * mask

    @torch.no_grad()
    def restore(self) -> None:
        for p, snap in zip(self.params, self.snapshots):
            p[: self.first_new].copy_(snap[: self.first_new])
            p[self.end_new :].copy_(snap[self.end_new :])

    def trainable_params(self) -> int:
        return sum((self.end_new - self.first_new) * (p[0].numel()) for p in self.params)


def apply_lora_to_gpt(
    gpt: UnifiedVoice,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_modules: Tuple[str, ...] = ("c_attn", "c_proj", "c_fc"),
    train_embeddings: bool = True,
    train_text_head: bool = False,
) -> Dict[str, int]:
    """Freeze base GPT weights and attach trainable LoRA adapters + key embeddings.

    train_text_head: also unfreeze text_head (needed for the Khmer v3 tokenizer,
    where new text_head rows must learn).
    """
    for param in gpt.parameters():
        param.requires_grad = False

    replaced = _replace_conv1d_with_lora(gpt.gpt, r, alpha, dropout, target_modules)

    if train_embeddings:
        attrs = ["lang_embedding", "text_embedding", "mel_head", "final_norm"]
        if train_text_head:
            attrs.append("text_head")
        for attr in attrs:
            mod = getattr(gpt, attr, None)
            if mod is not None:
                for param in mod.parameters():
                    param.requires_grad = True

    trainable_params = sum(p.numel() for p in gpt.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in gpt.parameters())
    return {
        "replaced_layers": replaced,
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def get_merged_gpt_state_dict(gpt: UnifiedVoice) -> Dict[str, torch.Tensor]:
    """Return a clean UnifiedVoice state dict with any LoRA adapters merged in."""
    lora_modules = {
        name: mod for name, mod in gpt.named_modules() if isinstance(mod, LoRAConv1D)
    }
    raw_sd = gpt.state_dict()
    if not lora_modules:
        return {k: v.detach().cpu() for k, v in raw_sd.items()}

    merged_sd: Dict[str, torch.Tensor] = {}
    for key, val in raw_sd.items():
        handled = False
        for prefix, mod in lora_modules.items():
            if key == f"{prefix}.base.weight":
                merged_sd[f"{prefix}.weight"] = mod.merged_weight().detach().cpu()
                handled = True
                break
            if key == f"{prefix}.base.bias":
                merged_sd[f"{prefix}.bias"] = val.detach().cpu()
                handled = True
                break
            if key.startswith(prefix + "."):
                handled = True
                break
        if not handled:
            merged_sd[key] = val.detach().cpu()
    return merged_sd


def save_gpt_checkpoint(
    gpt: UnifiedVoice,
    save_path: Path,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save UnifiedVoice weights atomically in IndexTTS load_checkpoint-compatible format."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")
    torch.save({"model": get_merged_gpt_state_dict(gpt), "meta": meta or {}}, tmp_path)
    tmp_path.replace(save_path)


def save_training_state(
    save_path: Path,
    gpt: UnifiedVoice,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically save full model, optimizer, scheduler, and loop state for crash-safe resume."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = save_path.with_suffix(save_path.suffix + ".tmp")
    payload = {
        "model": {k: v.detach().cpu() for k, v in gpt.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "meta": meta or {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(save_path)


def load_training_state(
    state_path: Path,
    gpt: UnifiedVoice,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> Dict[str, Any]:
    """Restore model, optimizer, scheduler, and counters from a saved training state."""
    state = torch.load(Path(state_path), map_location="cpu", weights_only=True)
    gpt.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    for param, param_state in optimizer.state.items():
        if not isinstance(param, torch.Tensor):
            continue
        target_dev = param.device
        for key, val in list(param_state.items()):
            if isinstance(val, torch.Tensor) and key != "step":
                param_state[key] = val.to(target_dev)
    scheduler.load_state_dict(state["scheduler"])
    return {
        "epoch": int(state["epoch"]),
        "global_step": int(state["global_step"]),
        "best_val_loss": float(state["best_val_loss"]),
        "meta": state.get("meta", {}),
    }


def _select_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_aux_paths(model_dir: Path) -> Dict[str, str]:
    w2v_dir = model_dir / "hf_cache" / "w2v-bert-2.0"
    camp_path = model_dir / "hf_cache" / "campplus_cn_common.bin"
    if w2v_dir.is_dir() and camp_path.is_file():
        return {"w2v_bert": str(w2v_dir), "campplus": str(camp_path)}
    from indextts.utils.model_download import ensure_models_available

    return ensure_models_available(str(model_dir))


def run_extract(args: argparse.Namespace) -> None:
    """Extract w2v-bert, semantic codec, CAMPPlus, emotion, and Whisper token features."""
    model_dir = Path(args.model_dir)
    cfg_path = Path(args.cfg_path) if args.cfg_path else model_dir / "config.yaml"
    dataset_dir = Path(args.dataset_dir)
    features_dir = Path(args.features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
    shard_size = int(getattr(args, "shard_size", 2000))
    precompute_emo_vec = bool(getattr(args, "precompute_emo_vec", True))
    if shard_size <= 0:
        pt_dir = features_dir / "pt"
        pt_dir.mkdir(parents=True, exist_ok=True)

    device = _select_device(args.device)
    cfg = OmegaConf.load(cfg_path)
    aux_paths = _resolve_aux_paths(model_dir)

    extract_features = SeamlessM4TFeatureExtractor.from_pretrained(
        aux_paths["w2v_bert"], local_files_only=True
    )
    semantic_model = Wav2Vec2BertModel.from_pretrained(
        aux_paths["w2v_bert"], local_files_only=True
    ).to(device)
    semantic_model.eval()

    stat_mean_var = torch.load(model_dir / cfg.w2v_stat, map_location="cpu", weights_only=True)
    semantic_mean = stat_mean_var["mean"].to(device)
    semantic_std = torch.sqrt(stat_mean_var["var"]).to(device)

    semantic_codec = EnhancedCodec(**cfg.semantic_codec, cfg=cfg.semantic_codec)
    semantic_codec.load_checkpoint(str(model_dir / "codec.pth"))
    semantic_codec = semantic_codec.to(device)
    semantic_codec.eval()

    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(
        torch.load(aux_paths["campplus"], map_location="cpu", weights_only=True)
    )
    campplus_model = campplus_model.to(device)
    campplus_model.eval()

    gpt_for_emo: Optional[UnifiedVoice] = None
    if precompute_emo_vec:
        gpt_ckpt_arg = getattr(args, "gpt_checkpoint", None)
        gpt_ckpt = Path(gpt_ckpt_arg) if gpt_ckpt_arg else model_dir / cfg.gpt_checkpoint
        gpt_for_emo = UnifiedVoice(**cfg.gpt, use_accel=False, spk_cond_mode="campplus")
        load_checkpoint(gpt_for_emo, str(gpt_ckpt))
        gpt_for_emo = gpt_for_emo.to(device)
        gpt_for_emo.eval()
        print(f">> Precomputing frozen emo_vec using: {gpt_ckpt}")

    tokenizer = get_tokenizer(
        multilingual=True,
        model_dir=str(model_dir),
        khmer_char_tokens=bool(cfg.gpt.get("khmer_char_tokens", False)),
    )

    for split in ("train", "val"):
        manifest_path = dataset_dir / f"{split}.jsonl"
        if not manifest_path.exists():
            continue

        rows = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit is not None:
            rows = rows[: args.limit]

        index_rows: List[Dict[str, Any]] = []
        shard_buf: List[Dict[str, Any]] = []
        shard_entries: List[Dict[str, Any]] = []

        for row in tqdm(rows, desc=f"Extracting {split}"):
            wav_path = Path(row["audio_path"])
            if not wav_path.is_absolute():
                wav_path = dataset_dir / wav_path

            audio_16k, _ = librosa.load(str(wav_path), sr=16000, mono=True)
            audio_tensor = torch.from_numpy(audio_16k).unsqueeze(0)

            inputs = extract_features(audio_16k, sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"].to(device)
            attention_mask = inputs["attention_mask"].to(device)

            with torch.no_grad():
                vq_emb = semantic_model(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                w2v_feat = (vq_emb.hidden_states[17] - semantic_mean) / semantic_std
                mel_codes, _ = semantic_codec.quantize(w2v_feat)

                fbank = torchaudio.compliance.kaldi.fbank(
                    audio_tensor.to(device),
                    num_mel_bins=80,
                    dither=0,
                    sample_frequency=16000,
                )
                fbank = fbank - fbank.mean(dim=0, keepdim=True)
                campplus_emb = campplus_model(fbank.unsqueeze(0))
                emo_vec = (
                    gpt_for_emo.get_emovec(
                        w2v_feat,
                        torch.tensor([w2v_feat.shape[1]], dtype=torch.long, device=device),
                    )
                    if gpt_for_emo is not None
                    else None
                )

            lang = str(row.get("lang", "km")).lower()
            text_ids = tokenizer.encode(f"<|{lang}|> {row['text']}", allowed_special="all")
            if len(text_ids) > int(cfg.gpt.max_text_tokens):
                continue
            if mel_codes.numel() > int(cfg.gpt.max_mel_tokens):
                continue

            if emo_vec is not None:
                item: Dict[str, Any] = {
                    "id": str(row["id"]),
                    "text_tokens": torch.tensor(text_ids, dtype=torch.int32),
                    "mel_codes": mel_codes.squeeze(0).to(torch.int16).cpu(),
                    "campplus_emb": campplus_emb.squeeze(0).half().cpu(),
                    "emo_vec": emo_vec.squeeze(0).half().cpu(),
                    "lang_id": lang_to_token(lang),
                }
            else:
                item = {
                    "text_tokens": torch.tensor(text_ids, dtype=torch.long),
                    "mel_codes": mel_codes.squeeze(0).long().cpu(),
                    "campplus_emb": campplus_emb.squeeze(0).float().cpu(),
                    "w2v_feat": w2v_feat.squeeze(0).float().cpu(),
                    "lang_id": lang_to_token(lang),
                }

            if shard_size > 0:
                shard_buf.append(item)
                if len(shard_buf) >= shard_size:
                    shard_entries.append(
                        _write_shard_file(shard_buf, features_dir, split, len(shard_entries))
                    )
                    shard_buf = []
            else:
                pt_rel = Path("pt") / f"{split}_{row['id']}.pt"
                torch.save(item, features_dir / pt_rel)
                index_rows.append({"id": row["id"], "feature_path": pt_rel.as_posix()})

        if shard_size > 0:
            if shard_buf or not shard_entries:
                shard_entries.append(
                    _write_shard_file(shard_buf, features_dir, split, len(shard_entries))
                )
            manifest_out = _write_shard_manifest(shard_entries, features_dir, split)
            total_saved = sum(int(entry["count"]) for entry in shard_entries)
            print(
                f">> {split}: saved {total_saved} items across {len(shard_entries)} shard(s) to {manifest_out}"
            )
        else:
            out_index = features_dir / f"{split}_index.jsonl"
            with open(out_index, "w", encoding="utf-8") as fout:
                for item in index_rows:
                    fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f">> {split}: saved {len(index_rows)} feature files to {out_index}")


def _evaluate(
    gpt: UnifiedVoice,
    loader: DataLoader,
    text_loss_weight: float,
    use_bf16: bool,
    device: str,
    freeze_conditioning: bool = True,
) -> Dict[str, Any]:
    gpt.eval()
    totals = {"loss": 0.0, "mel_loss": 0.0, "text_loss": 0.0}
    lang_loss_sums: Dict[str, float] = {}
    lang_counts: Dict[str, int] = {}
    steps = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 and device.startswith("cuda")
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        for batch in loader:
            with amp_ctx:
                losses = compute_gpt_training_loss(
                    gpt,
                    batch,
                    text_loss_weight=text_loss_weight,
                    return_logits=True,
                )
            for key in totals:
                totals[key] += float(losses[key].item())
            mel_logits = losses["mel_logits"]
            text_logits = losses["text_logits"]
            mel_targets = losses["mel_targets"]
            text_targets = losses["text_targets"]
            batch_lang_ids = batch["lang_ids"].to(mel_logits.device)
            for lid in batch_lang_ids.unique().tolist():
                mask = batch_lang_ids == lid
                count = int(mask.sum().item())
                if count == 0:
                    continue
                lang_name = LANG_ID_TO_NAME.get(int(lid), f"lang_{lid}")
                lang_mel = F.cross_entropy(
                    mel_logits[mask].float(), mel_targets[mask], ignore_index=-100
                )
                lang_txt = F.cross_entropy(
                    text_logits[mask].float(), text_targets[mask], ignore_index=-100
                )
                lang_loss = float((lang_mel + text_loss_weight * lang_txt).item())
                lang_loss_sums[lang_name] = lang_loss_sums.get(lang_name, 0.0) + lang_loss * count
                lang_counts[lang_name] = lang_counts.get(lang_name, 0) + count
            steps += 1
    gpt.train()
    if freeze_conditioning:
        set_conditioning_eval(gpt)
    if steps == 0:
        return {"loss": 0.0, "mel_loss": 0.0, "text_loss": 0.0, "by_lang": {}}
    return {
        **{k: v / steps for k, v in totals.items()},
        "by_lang": {name: lang_loss_sums[name] / lang_counts[name] for name in sorted(lang_counts)},
    }


def _load_split_datasets(dirs: List[Path], split: str) -> List[Dataset]:
    datasets: List[Dataset] = []
    for fdir in dirs:
        idx_path = resolve_feature_index(fdir, split)
        if idx_path is not None:
            ds = KhmerFeatureDataset(idx_path)
            if len(ds) > 0:
                datasets.append(ds)
    return datasets


def run_train(args: argparse.Namespace) -> None:
    """Fine-tune UnifiedVoice GPT on pre-extracted Khmer features with optional replay & resume."""
    model_dir = Path(args.model_dir)
    cfg_path = Path(args.cfg_path) if args.cfg_path else model_dir / "config.yaml"
    features_dir = Path(args.features_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = _select_device(args.device)
    is_cuda = device.startswith("cuda")
    if is_cuda and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = OmegaConf.load(cfg_path)
    freeze_conditioning = bool(getattr(args, "freeze_conditioning", True))
    seed = int(getattr(args, "seed", 42))
    replay_ratio = float(getattr(args, "replay_ratio", 0.2))
    save_every_steps = int(getattr(args, "save_every_steps", 0))

    gpt = UnifiedVoice(**cfg.gpt, use_accel=False, spk_cond_mode="campplus")
    if not args.from_scratch:
        gpt_ckpt = Path(args.gpt_checkpoint) if args.gpt_checkpoint else model_dir / cfg.gpt_checkpoint
        load_checkpoint(gpt, str(gpt_ckpt))
        print(f">> Loaded base GPT checkpoint: {gpt_ckpt}")
    gpt = gpt.to(device)
    khmer_char_tokens = bool(cfg.gpt.get("khmer_char_tokens", False))
    train_only = getattr(args, "train_only", None)
    row_guard: Optional[NewTextRowsGuard] = None
    if train_only == "new-text-rows":
        if args.lora:
            raise ValueError("--train-only new-text-rows cannot be used with --lora")
        if not khmer_char_tokens:
            raise ValueError("--train-only new-text-rows needs gpt.khmer_char_tokens: true in the config")
        from indextts.utils.km_tokens import KM_BASE_ID, NUM_KM_TOKENS

        row_guard = NewTextRowsGuard(gpt, KM_BASE_ID, KM_BASE_ID + NUM_KM_TOKENS)
        total = sum(p.numel() for p in gpt.parameters())
        print(
            f">> Stage A (new-text-rows): rows [{KM_BASE_ID}, {KM_BASE_ID + NUM_KM_TOKENS}) of "
            f"{', '.join(TEXT_ROW_PARAM_NAMES)} learn; {row_guard.trainable_params():,} / "
            f"{total:,} effective trainable params"
        )
        if freeze_conditioning:
            set_conditioning_eval(gpt)
    elif args.lora:
        lora_stats = apply_lora_to_gpt(
            gpt,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            train_text_head=khmer_char_tokens,
        )
        pct = 100.0 * lora_stats["trainable_params"] / max(1, lora_stats["total_params"])
        print(
            f">> LoRA enabled: {lora_stats['replaced_layers']} Conv1D layers wrapped, "
            f"{lora_stats['trainable_params']:,} / {lora_stats['total_params']:,} "
            f"trainable params ({pct:.2f}%)"
        )
        if freeze_conditioning:
            set_conditioning_eval(gpt)
    elif freeze_conditioning:
        cond_stats = freeze_conditioning_modules(gpt)
        pct = 100.0 * cond_stats["trainable_params"] / max(1, cond_stats["total_params"])
        print(
            f">> Conditioning frozen: {cond_stats['frozen_modules']} modules "
            f"({cond_stats['frozen_params']:,} params), "
            f"{cond_stats['trainable_params']:,} / {cond_stats['total_params']:,} "
            f"trainable params ({pct:.2f}%)"
        )
    gpt.train()
    if freeze_conditioning:
        set_conditioning_eval(gpt)

    train_index = resolve_feature_index(features_dir, "train")
    if train_index is None:
        raise FileNotFoundError(
            f"Could not find train_shards.json or train_index.jsonl under {features_dir}"
        )
    primary_train_ds = KhmerFeatureDataset(train_index)
    val_index = resolve_feature_index(features_dir, "val")
    val_parts: List[Dataset] = (
        [KhmerFeatureDataset(val_index)] if val_index is not None else []
    )

    replay_dirs = list(getattr(args, "replay_features_dir", None) or [])
    if replay_dirs:
        replay_train_parts = _load_split_datasets(replay_dirs, "train")
        if not replay_train_parts:
            raise FileNotFoundError(
                f"No train shards/index found in --replay-features-dir: {replay_dirs}"
            )
        replay_train_ds: Dataset = (
            replay_train_parts[0]
            if len(replay_train_parts) == 1
            else ConcatDataset(replay_train_parts)
        )
        train_ds: Dataset = ReplayMixedDataset(
            primary_train_ds,
            replay_train_ds,
            replay_ratio=replay_ratio,
            seed=seed,
        )
        print(
            f">> Replay mixer active: {len(primary_train_ds)} primary + "
            f"{train_ds.replay_count} replay/epoch (ratio={replay_ratio:.2f})"
        )
        val_parts.extend(_load_split_datasets(replay_dirs, "val"))
    else:
        train_ds = primary_train_ds

    val_parts = [ds for ds in val_parts if len(ds) > 0]
    val_ds: Optional[Dataset] = (
        None
        if not val_parts
        else (val_parts[0] if len(val_parts) == 1 else ConcatDataset(val_parts))
    )

    collate_fn = lambda b: collate_feature_batch(b, gpt.stop_text_token, gpt.stop_mel_token)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=is_cuda,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=is_cuda,
            collate_fn=collate_fn,
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    trainable_params = [p for p in gpt.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.96), weight_decay=args.weight_decay
    )
    total_steps = max(1, (len(train_loader) * args.epochs) // max(1, args.grad_accum))

    def _lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        progress = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_epoch = 1
    best_val_loss = float("inf")
    global_step = 0
    resume_path = getattr(args, "resume_state", None)
    if resume_path is not None:
        resumed = load_training_state(resume_path, gpt, optimizer, scheduler)
        start_epoch = resumed["epoch"] + 1
        global_step = resumed["global_step"]
        best_val_loss = resumed["best_val_loss"]
        gpt.train()
        if freeze_conditioning:
            set_conditioning_eval(gpt)
        print(
            f">> Resumed from {resume_path}: next_epoch={start_epoch}, "
            f"global_step={global_step}, best_val_loss={best_val_loss:.4f}"
        )

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if args.bf16 and is_cuda
        else contextlib.nullcontext()
    )

    for epoch in range(start_epoch, args.epochs + 1):
        if isinstance(train_ds, ReplayMixedDataset):
            train_ds.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for step_idx, batch in enumerate(pbar, start=1):
            with amp_ctx:
                losses = compute_gpt_training_loss(
                    gpt, batch, text_loss_weight=args.text_loss_weight
                )
                scaled_loss = losses["loss"] / max(1, args.grad_accum)
            scaled_loss.backward()
            running_loss += float(losses["loss"].item())

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                if row_guard is not None:
                    row_guard.restore()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if save_every_steps > 0 and global_step % save_every_steps == 0:
                    step_meta = {"epoch": epoch, "global_step": global_step}
                    save_gpt_checkpoint(gpt, output_dir / "gpt_latest.pth", meta=step_meta)
                    save_training_state(
                        output_dir / "train_state.pt",
                        gpt,
                        optimizer,
                        scheduler,
                        epoch=epoch - 1,
                        global_step=global_step,
                        best_val_loss=best_val_loss,
                        meta=step_meta,
                    )

            pbar.set_postfix(
                loss=f"{losses['loss'].item():.4f}",
                mel=f"{losses['mel_loss'].item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        avg_train_loss = running_loss / max(1, len(train_loader))
        meta: Dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": avg_train_loss,
        }

        if val_loader is not None:
            val_metrics = _evaluate(
                gpt,
                val_loader,
                args.text_loss_weight,
                args.bf16,
                device,
                freeze_conditioning=freeze_conditioning,
            )
            by_lang = val_metrics.get("by_lang", {})
            tracked_val = float(by_lang.get("km", val_metrics["loss"]))
            meta["val_loss"] = val_metrics["loss"]
            meta["val_by_lang"] = by_lang
            lang_msg = (
                " | " + ", ".join(f"{k}={v:.4f}" for k, v in by_lang.items())
                if by_lang
                else ""
            )
            print(
                f">> Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
                f"val_loss={val_metrics['loss']:.4f}, val_mel={val_metrics['mel_loss']:.4f}"
                f"{lang_msg}"
            )
            if tracked_val < best_val_loss:
                best_val_loss = tracked_val
                save_gpt_checkpoint(gpt, output_dir / "gpt_best.pth", meta=meta)
        else:
            print(f">> Epoch {epoch}: train_loss={avg_train_loss:.4f}")
            save_gpt_checkpoint(gpt, output_dir / "gpt_best.pth", meta=meta)

        save_gpt_checkpoint(gpt, output_dir / "gpt_latest.pth", meta=meta)
        save_training_state(
            output_dir / "train_state.pt",
            gpt,
            optimizer,
            scheduler,
            epoch=epoch,
            global_step=global_step,
            best_val_loss=best_val_loss,
            meta=meta,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract features and fine-tune IndexTTS-2.5 GPT for Khmer (km)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser("extract", help="Pre-extract frozen acoustic/text features.")
    ext.add_argument("--dataset-dir", type=Path, default=Path("outputs/khmer_dataset"))
    ext.add_argument("--features-dir", type=Path, default=Path("outputs/khmer_features"))
    ext.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    ext.add_argument("--cfg-path", type=Path, default=None)
    ext.add_argument("--gpt-checkpoint", type=Path, default=None)
    ext.add_argument("--precompute-emo-vec", action=argparse.BooleanOptionalAction, default=True)
    ext.add_argument("--shard-size", type=int, default=2000)
    ext.add_argument("--device", type=str, default=None)
    ext.add_argument("--limit", type=int, default=None)

    trn = sub.add_parser("train", help="Fine-tune UnifiedVoice GPT on extracted features.")
    trn.add_argument("--features-dir", type=Path, default=Path("outputs/khmer_features"))
    trn.add_argument("--output-dir", type=Path, default=Path("outputs/khmer_gpt_ckpt"))
    trn.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    trn.add_argument("--cfg-path", type=Path, default=None)
    trn.add_argument("--gpt-checkpoint", type=Path, default=None)
    trn.add_argument("--from-scratch", action="store_true")
    trn.add_argument("--freeze-conditioning", action=argparse.BooleanOptionalAction, default=True)
    trn.add_argument("--replay-features-dir", nargs="+", type=Path, default=None)
    trn.add_argument("--replay-ratio", type=float, default=0.2)
    trn.add_argument("--resume-state", type=Path, default=None)
    trn.add_argument("--save-every-steps", type=int, default=0)
    trn.add_argument("--seed", type=int, default=42)
    trn.add_argument("--epochs", type=int, default=20)
    trn.add_argument("--batch-size", type=int, default=8)
    trn.add_argument("--grad-accum", type=int, default=4)
    trn.add_argument("--lr", type=float, default=5e-5)
    trn.add_argument("--weight-decay", type=float, default=0.01)
    trn.add_argument("--warmup-steps", type=int, default=100)
    trn.add_argument("--text-loss-weight", type=float, default=0.01)
    trn.add_argument("--num-workers", type=int, default=2)
    trn.add_argument(
        "--train-only",
        choices=["new-text-rows"],
        default=None,
        help="Stage A for the Khmer v3 tokenizer: train only the new Khmer rows of "
        "text_embedding/text_head (old rows stay bit-exact).",
    )
    trn.add_argument("--lora", action="store_true")
    trn.add_argument("--lora-r", type=int, default=16)
    trn.add_argument("--lora-alpha", type=float, default=32.0)
    trn.add_argument("--lora-dropout", type=float, default=0.05)
    trn.add_argument("--bf16", action="store_true")
    trn.add_argument("--device", type=str, default=None)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        run_extract(args)
    elif args.command == "train":
        run_train(args)


if __name__ == "__main__":
    main()
