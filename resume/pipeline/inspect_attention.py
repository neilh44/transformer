import torch
import json
from model import ResumeEncoder

# Load vocab
with open("vocab.json", "r") as f:
    vocab = json.load(f)
stoi = vocab["stoi"]

model = ResumeEncoder()
model.load_state_dict(torch.load("resume_encoder.pth", map_location="cpu"))
model.eval()

text = "cooking chef"
ids = [stoi.get(c, 0) for c in text.lower()]
ids = ids[:64]
ids += [0] * (64 - len(ids))
x = torch.tensor([ids])

# character list for display
chars = list(text.lower().ljust(64))

with torch.no_grad():
    tok = model.token_emb(x)
    pos = model.position_emb(torch.arange(64))
    out = tok + pos

    for i, block in enumerate(model.blocks):
        attn_output, attn_weights = block.self_attn(out, out, out)
        
        # For each character, find which character it focused on most
        print(f"\n── Layer {i+1} ──")
        for row_idx in range(len(text)):
            top_idx = attn_weights[0][row_idx].argmax().item()
            print(f"  '{chars[row_idx]}' focused on → '{chars[top_idx]}'")
        
        out = block(out)

