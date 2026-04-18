"""
build_vocab.py — Build word-level vocabulary from labelled_resumes.json
========================================================================
Scans all "text" fields in labelled_resumes.json, tokenizes by word,
counts frequencies, keeps top N words → saves to vocab.json.

Usage:
  python build_vocab.py
  python build_vocab.py --size 1024   # larger vocab
"""

import json
import re
import argparse
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=512,
                    help="Max vocabulary size (default: 512)")
parser.add_argument("--input",  default="labelled_resumes.json")
parser.add_argument("--output", default="vocab.json")
args = parser.parse_args()

# ── 1. Load resumes ───────────────────────────────────────────
with open(args.input, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Loaded {len(data)} resumes from '{args.input}'")

# ── 2. Tokenize all text fields ───────────────────────────────
def tokenize(text: str) -> list:
    """Lowercase, remove punctuation, split by whitespace."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # keep letters and digits only
    return text.split()

counter = Counter()
for entry in data:
    tokens = tokenize(entry.get("text", ""))
    counter.update(tokens)

print(f"Total unique words found : {len(counter)}")

# ── 3. Build vocab ────────────────────────────────────────────
# Special tokens
PAD_TOKEN = "<PAD>"   # index 0 — padding
UNK_TOKEN = "<UNK>"   # index 1 — unknown words

special_tokens = [PAD_TOKEN, UNK_TOKEN]

# Top N most frequent words (excluding specials)
most_common = [word for word, _ in counter.most_common(args.size - len(special_tokens))]

vocab_words = special_tokens + most_common
vocab_size  = len(vocab_words)

stoi = {word: idx for idx, word in enumerate(vocab_words)}
itos = {idx: word for idx, word in enumerate(vocab_words)}

print(f"Vocabulary size          : {vocab_size}")
print(f"  <PAD> = 0, <UNK> = 1")
print(f"  Top 5 words: {most_common[:5]}")

# ── 4. Save vocab.json ────────────────────────────────────────
vocab = {
    "size" : vocab_size,
    "stoi" : stoi,
    "itos" : itos,
}

with open(args.output, "w", encoding="utf-8") as f:
    json.dump(vocab, f, indent=2)

print(f"\nvocab.json saved → '{args.output}'")
print(f"Done. Update tokenizer.py to use index 1 (<UNK>) for unknown words.")