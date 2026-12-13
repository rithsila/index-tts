#!/usr/bin/env python3
"""Expand a v2 IndexTTS-2.5 GPT checkpoint for the Khmer v3 tokenizer.

- Copies old text rows 0..old_n-1 unchanged.
- Moves the old extra "+1" row (index old_n) to the new last index (new_n).
- Starts each new Khmer row as the mean of the old byte-token rows of that
  Khmer unit. Same rule for text_embedding.weight, text_head.weight and
  text_head.bias.

Usage:
    uv run python tools/expand_khmer_vocab.py \
        --src checkpoints_25/gpt.pth \
        --cfg-path checkpoints_25/config_khmer_v3.yaml \
        --out checkpoints_25/khmer_v3/gpt_v3_init.pth
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from indextts.utils.km_tokens import (  # noqa: E402
    KM_BASE_ID,
    KM_TOKENS,
    KM_TOKENS_VERSION,
    NUM_KM_TOKENS,
)

TEXT_KEYS = ("text_embedding.weight", "text_head.weight", "text_head.bias")


def expand_rows(old: torch.Tensor, old_n: int, new_n: int, init_map: Dict[int, List[int]]) -> torch.Tensor:
    """Expand a [old_n + 1, ...] tensor to [new_n + 1, ...].

    init_map: new id (old_n <= id < new_n) -> list of old ids to average.
    """
    if old.shape[0] != old_n + 1:
        raise ValueError(f"expected {old_n + 1} rows, got {old.shape[0]}")
    if new_n <= old_n:
        raise ValueError(f"new_n ({new_n}) must be > old_n ({old_n})")
    missing = set(range(old_n, new_n)) - set(init_map)
    if missing:
        raise ValueError(f"no init rule for {len(missing)} new ids, e.g. {sorted(missing)[:3]}")

    out = old.new_empty((new_n + 1,) + tuple(old.shape[1:]))
    out[:old_n] = old[:old_n]
    out[new_n] = old[old_n]  # move the extra "+1" row to the end
    src = old.float()
    for new_id in range(old_n, new_n):
        ids = init_map[new_id]
        if not ids or min(ids) < 0 or max(ids) >= old_n:
            raise ValueError(f"bad source ids for new id {new_id}: {ids}")
        out[new_id] = src[ids].mean(dim=0).to(old.dtype)
    return out


def build_init_map(old_tokenizer) -> Dict[int, List[int]]:
    """new Khmer id -> old byte-token ids of the same text."""
    return {KM_BASE_ID + i: old_tokenizer.encode(tok) for i, tok in enumerate(KM_TOKENS)}


def expand_state_dict(sd: Dict[str, torch.Tensor], old_n: int, new_n: int, init_map) -> Dict[str, torch.Tensor]:
    out = dict(sd)
    for key in TEXT_KEYS:
        if key not in sd:
            raise KeyError(f"missing {key} in checkpoint")
        out[key] = expand_rows(sd[key], old_n, new_n, init_map)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    from omegaconf import OmegaConf

    from indextts.utils.tokenizer import get_tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("checkpoints_25/gpt.pth"))
    ap.add_argument("--cfg-path", type=Path, default=Path("checkpoints_25/config_khmer_v3.yaml"))
    ap.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints_25/khmer_v3/gpt_v3_init.pth"))
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.cfg_path)
    new_n = int(cfg.gpt.number_text_tokens)
    if not cfg.gpt.get("khmer_char_tokens", False):
        raise SystemExit("config must set gpt.khmer_char_tokens: true")
    if new_n != KM_BASE_ID + NUM_KM_TOKENS:
        raise SystemExit(f"config number_text_tokens={new_n}, expected {KM_BASE_ID + NUM_KM_TOKENS}")
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists (use --force)")

    old_tok = get_tokenizer(multilingual=True, model_dir=str(args.model_dir))
    old_n = old_tok.encoding.n_vocab
    init_map = build_init_map(old_tok)
    lens = [len(v) for v in init_map.values()]
    print(f">> old_n={old_n} new_n={new_n} new tokens={len(init_map)} "
          f"source ids per token: min={min(lens)} max={max(lens)}")

    print(f">> loading {args.src}")
    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    new_sd = expand_state_dict(sd, old_n, new_n, init_map)

    for key in TEXT_KEYS:
        t = new_sd[key]
        if not torch.isfinite(t.float()).all():
            raise SystemExit(f"non-finite values in {key}")
        print(f">> {key}: {tuple(sd[key].shape)} -> {tuple(t.shape)}")

    meta = {
        "src": str(args.src),
        "src_sha256": sha256_file(args.src),
        "old_n": old_n,
        "new_n": new_n,
        "km_tokens_version": KM_TOKENS_VERSION,
        "init": "mean_of_old_byte_rows",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    torch.save({"model": new_sd, "khmer_v3_init": meta}, tmp)
    os.replace(tmp, args.out)
    print(f">> saved {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
