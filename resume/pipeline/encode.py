import torch
import json
from model import ResumeEncoder  # ← same import as train.py

# ── 1. Load vocab ──────────────────────────────────────────
with open("vocab.json", "r") as f:
    vocab = json.load(f)

stoi = vocab["stoi"]
vocab_size = vocab["vocab_size"]

# ── 2. Load trained weights ────────────────────────────────
model = ResumeEncoder()
model.load_state_dict(torch.load("resume_encoder.pth", map_location="cpu"))
model.eval()

# ── 3. Encode function ─────────────────────────────────────
def encode_text(text, context_len=64):
    text = text.lower()
    ids = [stoi.get(c, 0) for c in text]
    ids = ids[:context_len]
    ids += [0] * (context_len - len(ids))
    x = torch.tensor([ids])
    with torch.no_grad():
        vector = model(x)         # shape: (1, T, vocab_size)
        vector = vector.mean(dim=1)  # collapse to (1, embed_dim)
    return vector.squeeze(0)

# ── 4. Test ────────────────────────────────────────────────
import os

if __name__ == "__main__":
    resume_folder = "resumes"  # folder name
    
    for filename in os.listdir(resume_folder):
        if filename.endswith(".txt"):
            filepath = os.path.join(resume_folder, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()
            
            vec = encode_text(text)
            print(f"{filename} → shape: {vec.shape} | first 3 dims: {vec[:3].tolist()}")