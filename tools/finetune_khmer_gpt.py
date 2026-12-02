#!/usr/bin/env python3
"""Extract frozen features and fine-tune IndexTTS-2.5 GPT for Khmer (km)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
from omegaconf import OmegaConf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio
from tqdm import tqdm
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
from transformers.pytorch_utils import Conv1D

from indextts.codec.models import EnhancedCodec
from indextts.gpt.model_v2 import UnifiedVoice
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.tokenizer import get_tokenizer, lang_to_token


class KhmerFeatureDataset(Dataset):
    """Dataset of pre-extracted .pt feature files listed in a JSONL index."""

    def __init__(self, index_path: Path):
        self.index_path = Path(index_path)
        self.base_dir = self.index_path.parent
        self.records: List[Dict[str, Any]] = []
        with open(self.index_path, "r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        feat_path = Path(rec["feature_path"])
        if not feat_path.is_absolute():
            feat_path = self.base_dir / feat_path
        data = torch.load(feat_path, map_location="cpu", weights_only=True)
        return data


def collate_feature_batch(
    batch: List[Dict[str, Any]],
    stop_text_token: int,
    stop_mel_token: int,
) -> Dict[str, torch.Tensor]:
    """Pad variable-length text, mel codes, and w2v features into a batch dict."""
    bsz = len(batch)
    max_text = max(item["text_tokens"].numel() for item in batch)
    max_mel = max(item["mel_codes"].numel() for item in batch)
    max_w2v = max(item["w2v_feat"].shape[0] for item in batch)
    w2v_dim = batch[0]["w2v_feat"].shape[1]
    camp_dim = batch[0]["campplus_emb"].numel()

    text_tokens = torch.full((bsz, max_text), stop_text_token, dtype=torch.long)
    text_lengths = torch.zeros(bsz, dtype=torch.long)
    mel_codes = torch.full((bsz, max_mel), stop_mel_token, dtype=torch.long)
    mel_lengths = torch.zeros(bsz, dtype=torch.long)
    w2v_feat = torch.zeros((bsz, max_w2v, w2v_dim), dtype=torch.float32)
    w2v_lengths = torch.zeros(bsz, dtype=torch.long)
    campplus_emb = torch.zeros((bsz, camp_dim), dtype=torch.float32)
    lang_ids = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        t = item["text_tokens"].long().view(-1)
        m = item["mel_codes"].long().view(-1)
        w = item["w2v_feat"].float()
        text_tokens[i, : t.numel()] = t
        text_lengths[i] = t.numel()
        mel_codes[i, : m.numel()] = m
        mel_lengths[i] = m.numel()
        w2v_feat[i, : w.shape[0]] = w
        w2v_lengths[i] = w.shape[0]
        campplus_emb[i] = item["campplus_emb"].float().view(-1)
        lang_ids[i] = int(item["lang_id"])

    return {
        "text_tokens": text_tokens,
        "text_lengths": text_lengths,
        "mel_codes": mel_codes,
        "mel_lengths": mel_lengths,
        "w2v_feat": w2v_feat,
        "w2v_lengths": w2v_lengths,
        "campplus_emb": campplus_emb,
        "lang_ids": lang_ids,
    }


def compute_gpt_training_loss(
    gpt: UnifiedVoice,
    batch: Dict[str, torch.Tensor],
    text_loss_weight: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """Compute masked text + mel cross-entropy loss for IndexTTS-2.5 UnifiedVoice."""
    device = next(gpt.parameters()).device

    campplus_emb = batch["campplus_emb"].to(device)
    w2v_feat = batch["w2v_feat"].to(device)
    w2v_lengths = batch["w2v_lengths"].to(device)
    lang_ids = batch["lang_ids"].to(device)

    text_inputs = batch["text_tokens"][:, : gpt.max_text_tokens].to(device)
    text_lengths = batch["text_lengths"].to(device).clamp(max=gpt.max_text_tokens)
    mel_codes = batch["mel_codes"][:, : gpt.max_mel_tokens].to(device)
    mel_lengths = batch["mel_lengths"].to(device).clamp(max=gpt.max_mel_tokens)

    spk_cond = gpt.spk_emb_proj(campplus_emb)
    if spk_cond.ndim != 3:
        spk_cond = spk_cond.unsqueeze(1)

    emo_ori = gpt.get_emo_conditioning(w2v_feat.transpose(1, 2), w2v_lengths)
    emo_vec = gpt.emo_layer(gpt.emovec_layer(emo_ori))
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

    text_inputs = gpt.set_text_padding(text_inputs.clone(), text_lengths)
    text_inputs = F.pad(text_inputs, (0, 1), value=gpt.stop_text_token)
    text_inputs, text_targets = gpt.build_aligned_inputs_and_targets(
        text_inputs, gpt.start_text_token, gpt.stop_text_token
    )
    text_emb = gpt.text_embedding(text_inputs) + gpt.text_pos_embedding(text_inputs)
    if getattr(gpt, "spk_cond_mode", None) == "campplus" and hasattr(gpt, "lang_embedding"):
        text_emb = text_emb + gpt.lang_embedding(lang_ids).unsqueeze(1)

    mel_codes = gpt.set_mel_padding(mel_codes.clone(), mel_lengths)
    mel_codes = F.pad(mel_codes, (0, 1), value=gpt.stop_mel_token)
    mel_codes, mel_targets = gpt.build_aligned_inputs_and_targets(
        mel_codes, gpt.start_mel_token, gpt.stop_mel_token
    )
    mel_emb = gpt.mel_embedding(mel_codes) + gpt.mel_pos_embedding(mel_codes)

    text_logits, mel_logits = gpt.get_logits(
        conds,
        text_emb,
        gpt.text_head,
        mel_emb,
        gpt.mel_head,
        get_attns=False,
        return_latent=False,
    )

    text_pos = torch.arange(text_targets.size(1), device=device).unsqueeze(0)
    mel_pos = torch.arange(mel_targets.size(1), device=device).unsqueeze(0)
    masked_text_targets = text_targets.masked_fill(text_pos > text_lengths.unsqueeze(1), -100)
    masked_mel_targets = mel_targets.masked_fill(mel_pos > mel_lengths.unsqueeze(1), -100)

    text_loss = F.cross_entropy(text_logits, masked_text_targets, ignore_index=-100)
    mel_loss = F.cross_entropy(mel_logits, masked_mel_targets, ignore_index=-100)
    total_loss = mel_loss + text_loss_weight * text_loss

    return {
        "loss": total_loss,
        "mel_loss": mel_loss,
        "text_loss": text_loss,
    }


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


def apply_lora_to_gpt(
    gpt: UnifiedVoice,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_modules: Tuple[str, ...] = ("c_attn", "c_proj", "c_fc"),
    train_embeddings: bool = True,
) -> Dict[str, int]:
    """Freeze base GPT weights and attach trainable LoRA adapters + key embeddings."""
    for param in gpt.parameters():
        param.requires_grad = False

    replaced = _replace_conv1d_with_lora(gpt.gpt, r, alpha, dropout, target_modules)

    if train_embeddings:
        for attr in ("lang_embedding", "text_embedding", "mel_head", "final_norm"):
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
    """Save UnifiedVoice weights in IndexTTS load_checkpoint-compatible format."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": get_merged_gpt_state_dict(gpt), "meta": meta or {}}, save_path)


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
    """Extract w2v-bert, semantic codec, CAMPPlus, and Whisper token features."""
    model_dir = Path(args.model_dir)
    cfg_path = Path(args.cfg_path) if args.cfg_path else model_dir / "config.yaml"
    dataset_dir = Path(args.dataset_dir)
    features_dir = Path(args.features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)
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

    tokenizer = get_tokenizer(multilingual=True, model_dir=str(model_dir))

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

            lang = str(row.get("lang", "km")).lower()
            text_ids = tokenizer.encode(f"<|{lang}|> {row['text']}", allowed_special="all")
            if len(text_ids) > int(cfg.gpt.max_text_tokens):
                continue
            if mel_codes.numel() > int(cfg.gpt.max_mel_tokens):
                continue

            pt_rel = Path("pt") / f"{split}_{row['id']}.pt"
            torch.save(
                {
                    "text_tokens": torch.tensor(text_ids, dtype=torch.long),
                    "mel_codes": mel_codes.squeeze(0).long().cpu(),
                    "campplus_emb": campplus_emb.squeeze(0).float().cpu(),
                    "w2v_feat": w2v_feat.squeeze(0).float().cpu(),
                    "lang_id": lang_to_token(lang),
                },
                features_dir / pt_rel,
            )
            index_rows.append({"id": row["id"], "feature_path": pt_rel.as_posix()})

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
) -> Dict[str, float]:
    gpt.eval()
    totals = {"loss": 0.0, "mel_loss": 0.0, "text_loss": 0.0}
    steps = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16 and device.startswith("cuda")
        else contextlib.nullcontext()
    )
    with torch.no_grad():
        for batch in loader:
            with amp_ctx:
                losses = compute_gpt_training_loss(gpt, batch, text_loss_weight=text_loss_weight)
            for key in totals:
                totals[key] += float(losses[key].item())
            steps += 1
    gpt.train()
    if steps == 0:
        return totals
    return {k: v / steps for k, v in totals.items()}


def run_train(args: argparse.Namespace) -> None:
    """Fine-tune UnifiedVoice GPT on pre-extracted Khmer features."""
    model_dir = Path(args.model_dir)
    cfg_path = Path(args.cfg_path) if args.cfg_path else model_dir / "config.yaml"
    features_dir = Path(args.features_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = _select_device(args.device)
    cfg = OmegaConf.load(cfg_path)

    gpt = UnifiedVoice(**cfg.gpt, use_accel=False, spk_cond_mode="campplus")
    if not args.from_scratch:
        gpt_ckpt = Path(args.gpt_checkpoint) if args.gpt_checkpoint else model_dir / cfg.gpt_checkpoint
        load_checkpoint(gpt, str(gpt_ckpt))
        print(f">> Loaded base GPT checkpoint: {gpt_ckpt}")
    gpt = gpt.to(device)
    if args.lora:
        lora_stats = apply_lora_to_gpt(
            gpt,
            r=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
        pct = 100.0 * lora_stats["trainable_params"] / max(1, lora_stats["total_params"])
        print(
            f">> LoRA enabled: {lora_stats['replaced_layers']} Conv1D layers wrapped, "
            f"{lora_stats['trainable_params']:,} / {lora_stats['total_params']:,} "
            f"trainable params ({pct:.2f}%)"
        )
    gpt.train()

    train_ds = KhmerFeatureDataset(features_dir / "train_index.jsonl")
    val_index = features_dir / "val_index.jsonl"
    val_ds = KhmerFeatureDataset(val_index) if val_index.exists() else None

    collate_fn = lambda b: collate_feature_batch(b, gpt.stop_text_token, gpt.stop_mel_token)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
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

    best_val_loss = float("inf")
    global_step = 0
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if args.bf16 and device.startswith("cuda")
        else contextlib.nullcontext()
    )

    for epoch in range(1, args.epochs + 1):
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
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            pbar.set_postfix(
                loss=f"{losses['loss'].item():.4f}",
                mel=f"{losses['mel_loss'].item():.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        avg_train_loss = running_loss / max(1, len(train_loader))
        meta = {"epoch": epoch, "global_step": global_step, "train_loss": avg_train_loss}

        if val_loader is not None:
            val_metrics = _evaluate(gpt, val_loader, args.text_loss_weight, args.bf16, device)
            meta["val_loss"] = val_metrics["loss"]
            print(
                f">> Epoch {epoch}: train_loss={avg_train_loss:.4f}, "
                f"val_loss={val_metrics['loss']:.4f}, val_mel={val_metrics['mel_loss']:.4f}"
            )
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                save_gpt_checkpoint(gpt, output_dir / "gpt_best.pth", meta=meta)
        else:
            print(f">> Epoch {epoch}: train_loss={avg_train_loss:.4f}")
            save_gpt_checkpoint(gpt, output_dir / "gpt_best.pth", meta=meta)

        save_gpt_checkpoint(gpt, output_dir / "gpt_latest.pth", meta=meta)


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
    ext.add_argument("--device", type=str, default=None)
    ext.add_argument("--limit", type=int, default=None)

    trn = sub.add_parser("train", help="Fine-tune UnifiedVoice GPT on extracted features.")
    trn.add_argument("--features-dir", type=Path, default=Path("outputs/khmer_features"))
    trn.add_argument("--output-dir", type=Path, default=Path("outputs/khmer_gpt_ckpt"))
    trn.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    trn.add_argument("--cfg-path", type=Path, default=None)
    trn.add_argument("--gpt-checkpoint", type=Path, default=None)
    trn.add_argument("--from-scratch", action="store_true")
    trn.add_argument("--epochs", type=int, default=20)
    trn.add_argument("--batch-size", type=int, default=8)
    trn.add_argument("--grad-accum", type=int, default=4)
    trn.add_argument("--lr", type=float, default=5e-5)
    trn.add_argument("--weight-decay", type=float, default=0.01)
    trn.add_argument("--warmup-steps", type=int, default=100)
    trn.add_argument("--text-loss-weight", type=float, default=0.01)
    trn.add_argument("--num-workers", type=int, default=2)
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
