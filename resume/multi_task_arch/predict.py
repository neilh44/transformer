import torch
import json
import os
from model import ResumeEncoder
from tokenizer import encode

# ── 1. Load labels ─────────────────────────────────────────
with open("labels.json", "r") as f:
    labels = json.load(f)

locations   = labels["locations"]
skills_list = labels["skills"]
educations  = labels["educations"]
experiences = labels["experiences"]
companies   = labels["companies"]

context_length = 64

# ── 2. Load model ──────────────────────────────────────────
model = ResumeEncoder()
model.load_state_dict(torch.load("resume_encoder.pth", map_location="cpu"))
model.eval()

# ── 3. Predict ─────────────────────────────────────────────
def predict(text):
    ids = encode(text)
    ids = ids[:context_length]
    ids += [0] * (context_length - len(ids))
    x = torch.tensor([ids])

    with torch.no_grad():
        loc_logits, skill_logits, edu_logits, exp_logits, comp_logits = model(x)

    loc_id  = loc_logits.argmax(dim=-1).item()
    skill_id = skill_logits.argmax(dim=-1).item()
    edu_id  = edu_logits.argmax(dim=-1).item()
    exp_id  = exp_logits.argmax(dim=-1).item()
    comp_id = comp_logits.argmax(dim=-1).item()

    print("\n── Prediction ──────────────────────────────")
    print(f"  Location  : {locations[loc_id]}")
    print(f"  Skill     : {skills_list[skill_id]}")
    print(f"  Education : {educations[edu_id]}")
    print(f"  Experience: {experiences[exp_id]}")
    print(f"  Company   : {companies[comp_id]}")
    print()

# ── 4. Run on all resumes ──────────────────────────────────
if __name__ == "__main__":
    for filename in os.listdir("resumes"):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join("resumes", filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"\n══ {filename} ══")
        predict(text)