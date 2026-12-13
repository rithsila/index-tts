#!/usr/bin/env python3
"""Re-tokenize existing IndexTTS feature shards for the Khmer v3 tokenizer.

Only ``text_tokens`` changes. Audio features (mel_codes, campplus_emb,
emo_vec, ...) are copied as-is, so no new audio extraction is needed.

Each input shard ``<features-dir>/shards/<name>.pt`` becomes
``<output-dir>/shards/<name>.pt`` with the same items in the same order.
``*_shards.json`` / ``*_index.jsonl`` manifests are copied unchanged
(item counts do not change).

Checks (the script stops on any failure):
- old ids decode to text that re-encodes to the same old ids
- new ids decode back to the exact same text
- texts with no Khmer chars keep identical ids (zh/en replay)
- no item exceeds gpt.max_text_tokens

Usage:
    uv run python tools/retokenize_khmer_shards.py \
        --features-dir outputs/khmer_features_v2 \
        --output-dir outputs/khmer_features_v3 \
        --cfg-path checkpoints_25/config_khmer_v3.yaml
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from indextts.utils.km_tokens import KM_BASE_ID, is_khmer_char  # noqa: E402


class RetokenizeError(RuntimeError):
    pass


def retokenize_items(
    items: List[Dict[str, Any]], old_tok, new_tok, max_text_tokens: int
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Return new items (shallow copies) and stats. Raises RetokenizeError."""
    stats = {"items": 0, "khmer_items": 0, "old_tokens": 0, "new_tokens": 0, "max_new": 0}
    out = []
    for item in items:
        old_ids = [int(i) for i in item["text_tokens"].view(-1).tolist()]
        text = old_tok.decode(old_ids)
        item_id = item.get("id", "?")
        if old_tok.encode(text, allowed_special="all") != old_ids:
            raise RetokenizeError(f"{item_id}: old ids do not round-trip")
        if not text.startswith("<|"):
            raise RetokenizeError(f"{item_id}: text has no <|lang|> prefix: {text[:30]!r}")

        new_ids = new_tok.encode(text, allowed_special="all")
        if new_tok.decode(new_ids) != text:
            raise RetokenizeError(f"{item_id}: new ids do not round-trip")
        has_km = any(is_khmer_char(ch) for ch in text)
        if not has_km and new_ids != old_ids:
            raise RetokenizeError(f"{item_id}: non-Khmer ids changed")
        if len(new_ids) > max_text_tokens:
            raise RetokenizeError(f"{item_id}: {len(new_ids)} tokens > max_text_tokens {max_text_tokens}")

        new_item = dict(item)
        new_item["text_tokens"] = torch.tensor(new_ids, dtype=item["text_tokens"].dtype)
        out.append(new_item)

        stats["items"] += 1
        stats["khmer_items"] += int(has_km)
        stats["old_tokens"] += len(old_ids)
        stats["new_tokens"] += len(new_ids)
        stats["max_new"] = max(stats["max_new"], len(new_ids))
    return out, stats


def main() -> int:
    from omegaconf import OmegaConf

    from indextts.utils.tokenizer import get_tokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cfg-path", type=Path, default=Path("checkpoints_25/config_khmer_v3.yaml"))
    ap.add_argument("--model-dir", type=Path, default=Path("checkpoints_25"))
    ap.add_argument("--force", action="store_true", help="overwrite existing output shards")
    args = ap.parse_args()

    if args.features_dir.resolve() == args.output_dir.resolve():
        raise SystemExit("--output-dir must differ from --features-dir")
    cfg = OmegaConf.load(args.cfg_path)
    if not cfg.gpt.get("khmer_char_tokens", False):
        raise SystemExit("config must set gpt.khmer_char_tokens: true")
    max_text = int(cfg.gpt.max_text_tokens)

    old_tok = get_tokenizer(multilingual=True, model_dir=str(args.model_dir))
    new_tok = get_tokenizer(multilingual=True, model_dir=str(args.model_dir), khmer_char_tokens=True)

    shards = sorted((args.features_dir / "shards").glob("*.pt"))
    if not shards:
        raise SystemExit(f"no shards in {args.features_dir / 'shards'}")
    (args.output_dir / "shards").mkdir(parents=True, exist_ok=True)

    total = {"items": 0, "khmer_items": 0, "old_tokens": 0, "new_tokens": 0, "max_new": 0}
    for shard in shards:
        dst = args.output_dir / "shards" / shard.name
        if dst.exists() and not args.force:
            raise SystemExit(f"{dst} exists (use --force)")
        items = torch.load(shard, map_location="cpu", weights_only=False)
        if not isinstance(items, list):
            raise SystemExit(f"{shard}: expected a list of items, got {type(items).__name__}")
        try:
            new_items, st = retokenize_items(items, old_tok, new_tok, max_text)
        except RetokenizeError as e:
            raise SystemExit(f"{shard.name}: {e}")
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(new_items, tmp)
        os.replace(tmp, dst)
        for k in total:
            total[k] = max(total[k], st[k]) if k == "max_new" else total[k] + st[k]
        ratio = st["new_tokens"] / max(st["old_tokens"], 1)
        print(f">> {shard.name}: {st['items']} items ({st['khmer_items']} Khmer), "
              f"tokens {st['old_tokens']} -> {st['new_tokens']} ({ratio:.2f}x), max {st['max_new']}")

    for manifest in list(args.features_dir.glob("*_shards.json")) + list(args.features_dir.glob("*_index.jsonl")):
        shutil.copy2(manifest, args.output_dir / manifest.name)
        print(f">> copied {manifest.name}")

    report = dict(total, max_text_tokens=max_text, km_base_id=KM_BASE_ID, shards=len(shards))
    (args.output_dir / "retokenize_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f">> done: {json.dumps(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
