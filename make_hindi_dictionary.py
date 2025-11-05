#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a Hindi vocabulary/dictionary from datasets or local text.
Outputs:
  - hindi_vocab.tsv         (token \t frequency)
  - hindi_dictionary.jsonl  (token metadata rows)
"""

import os
import sys
import json
import argparse
from collections import Counter
from typing import Iterable, List

from tqdm import tqdm
import regex as re

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except Exception:
    HAS_DATASETS = False

# --------- Regex helpers ---------
# A quick check that a string contains Devanagari characters
HAS_HINDI = re.compile(r"[\u0900-\u097F]")

# Extended grapheme clusters (accurate for Devanagari + combining marks)
GRAPHEME = re.compile(r"\X", re.UNICODE)

# Hindi-aware "word" pattern:
#  - group1: Devanagari cluster (base + nukta + matras + (virama+ZW[JN]?+next)*)
#  - group2: numbers
#  - group3: ascii words/identifiers
PAT = re.compile(r"""(
    \p{Devanagari}(?:\u093C)?                                          # base + optional nukta
    (?:[\u0900-\u0903\u093A-\u094F\u0951-\u0954\u1CD0-\u1CF6\u1CF8-\u1CF9\uA8E0-\uA8FF])*  # marks
    (?:\u094D[\u200C\u200D]?\p{Devanagari})*                           # halant + (ZWJ/ZWNJ) + next
)
|([0-9]+)
|([A-Za-z]+(?:[-_][A-Za-z0-9]+)*)""", re.VERBOSE | re.UNICODE)

# Optional lightweight normalization: collapse whitespace, strip NBSP.
def normalize_line(s: str) -> str:
    s = s.replace("\u00A0", " ").strip()
    return re.sub(r"\s+", " ", s)

def hindi_tokens(line: str, only_hindi=True) -> List[str]:
    """Return tokens; if only_hindi=True keep only Devanagari matches (group1)."""
    toks = []
    for m in PAT.finditer(line):
        t = m.group(1) or ("" if only_hindi else (m.group(2) or m.group(3) or ""))
        if t:
            toks.append(t)
    return toks

# --------- Dataset readers ---------
def stream_hf_dataset(name: str, config: str = None, split: str = "train") -> Iterable[str]:
    if not HAS_DATASETS:
        raise RuntimeError("🤗 datasets not installed or unavailable. Install and retry.")
    if config:
        ds = load_dataset(name, config, split=split)
    else:
        ds = load_dataset(name, split=split)
    # Heuristic: pick the first available text-like field
    text_fields = None
    sample = ds[0]
    text_fields = [k for k, v in sample.items() if isinstance(v, str)]
    field = text_fields[0] if text_fields else None
    if field is None:
        # common schema fallbacks
        for cand in ("text", "content", "sentence"):
            if cand in sample:
                field = cand
                break
    if field is None:
        raise RuntimeError(f"Could not identify text field in dataset {name=} {config=}.")
    for ex in ds:
        t = ex.get(field, "")
        if t and HAS_HINDI.search(t):
            yield t

def stream_txt_folder(folder: str) -> Iterable[str]:
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith((".txt", ".jsonl")):
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        yield line.rstrip("\n")

# --------- Main builder ---------
def build_dictionary(
    sources: List[str],
    max_docs: int,
    only_hindi: bool,
    min_freq: int,
    out_prefix: str
):
    freq = Counter()
    docs_seen = 0

    def iter_sources():
        for src in sources:
            # Parse "hf:name[:config][:split]" or "txt:/path"
            if src.startswith("hf:"):
                if not HAS_DATASETS:
                    raise RuntimeError("Install 'datasets' to use hf: sources.")
                parts = src.split(":")
                if len(parts) == 2:
                    name, config, split = parts[1], None, "train"
                elif len(parts) == 3:
                    _, name, config = parts
                    split = "train"
                else:
                    _, name, config, split = parts[0], parts[1], parts[2], parts[3]
                for t in stream_hf_dataset(name, config, split):
                    yield t
            elif src.startswith("txt:"):
                folder = src.split(":", 1)[1]
                for t in stream_txt_folder(folder):
                    yield t
            else:
                # direct file
                if os.path.isdir(src):
                    for t in stream_txt_folder(src):
                        yield t
                else:
                    with open(src, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            yield line.rstrip("\n")

    for raw in tqdm(iter_sources(), desc="Reading", unit="lines"):
        text = normalize_line(raw)
        if not text or not HAS_HINDI.search(text):
            continue
        toks = hindi_tokens(text, only_hindi=only_hindi)
        if toks:
            freq.update(toks)
            docs_seen += 1
            if max_docs and docs_seen >= max_docs:
                break

    # Apply minimum frequency
    items = [(t, c) for t, c in freq.items() if c >= min_freq]
    # Sort by frequency desc, then lexicographically for stability
    items.sort(key=lambda x: (-x[1], x[0]))

    # Write TSV
    tsv_path = f"{out_prefix}_vocab.tsv"
    with open(tsv_path, "w", encoding="utf-8") as f:
        for t, c in items:
            f.write(f"{t}\t{c}\n")

    # Write JSONL with extras
    jsonl_path = f"{out_prefix}_dictionary.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rank, (t, c) in enumerate(items, 1):
            graphemes = GRAPHEME.findall(t)
            meta = {
                "token": t,
                "freq": int(c),
                "rank": rank,
                "graphemes": len(graphemes),
                "codepoints": len(t),
            }
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")

    print(f"✅ Wrote: {tsv_path} ({len(items):,} entries)")
    print(f"✅ Wrote: {jsonl_path} ({len(items):,} entries)")

def parse_args():
    p = argparse.ArgumentParser(description="Build Hindi dictionary from datasets/text.")
    p.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help=(
            "Input sources. Options:\n"
            "  hf:<name>[:<config>[:<split>]]   e.g. hf:oscar-corpus/oscar:unshuffled_deduplicated_hi:train\n"
            "  txt:<folder>                      read all .txt/.jsonl under folder\n"
            "  /path/file.txt or /path/folder    direct files or folders"
        ),
    )
    p.add_argument("--max_docs", type=int, default=0, help="Stop after N lines/docs (0 = all).")
    p.add_argument("--min_freq", type=int, default=2, help="Keep tokens with frequency >= min_freq.")
    p.add_argument("--only_hindi", action="store_true", help="Keep only Devanagari tokens (recommended).")
    p.add_argument("--out_prefix", default="hindi", help="Output prefix (default: 'hindi').")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    build_dictionary(
        sources=args.sources,
        max_docs=args.max_docs,
        only_hindi=args.only_hindi,
        min_freq=args.min_freq,
        out_prefix=args.out_prefix
    )
