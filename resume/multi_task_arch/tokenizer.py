"""
tokenizer.py — Word-level tokenizer using vocab.json
=====================================================
Replaces the old character-level tokenizer.
vocab size : 512
<PAD>      : index 0
<UNK>      : index 1  (unknown words fall back to this)
"""

import re
import json

# ── Load vocab ────────────────────────────────────────────────
with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

stoi      = vocab["stoi"]
itos      = vocab["itos"]
VOCAB_SIZE = vocab["size"]   # 512

PAD_ID = stoi["<PAD>"]   # 0
UNK_ID = stoi["<UNK>"]   # 1


# ── Tokenize ──────────────────────────────────────────────────
def tokenize(text: str) -> list:
    """Lowercase, strip punctuation, split by whitespace → word list."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


# ── Encode ────────────────────────────────────────────────────
def encode(text: str) -> list:
    """Convert raw text → list of token IDs. Unknown words → UNK_ID (1)."""
    return [stoi.get(token, UNK_ID) for token in tokenize(text)]


# ── Decode ────────────────────────────────────────────────────
def decode(ids: list) -> str:
    """Convert list of token IDs → text string."""
    return " ".join(itos.get(str(i), "<UNK>") for i in ids)


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    test = "Senior Python developer with 5 years experience in Bengaluru"
    ids  = encode(test)
    print(f"Input   : {test}")
    print(f"Encoded : {ids}")
    print(f"Decoded : {decode(ids)}")
    print(f"Vocab size: {VOCAB_SIZE}")