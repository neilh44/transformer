"""
encoder_train.py — Train ResumeEncoder
========================================
Flow:
  Raw resume text → tokenize → Transformer → predict 5 labels
    - skills     : multi-hot BCE loss
    - experience : cross entropy (5 buckets: fresher/junior/mid/senior/lead)
    - company    : cross entropy
    - education  : cross entropy
    - location   : cross entropy

Usage:
  python encoder_train.py
  python encoder_train.py --epochs 1000 --batch 32
  python encoder_train.py --resume
"""

import argparse
import json
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from tokenizer import encode, VOCAB_SIZE, PAD_ID


# ══════════════════════════════════════════════════════════════
# 0.  ARGS
# ══════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--epochs",   type=int,   default=1000)
parser.add_argument("--batch",    type=int,   default=32)
parser.add_argument("--lr",       type=float, default=1e-3)
parser.add_argument("--context",  type=int,   default=128)
parser.add_argument("--embed",    type=int,   default=128)
parser.add_argument("--resume",   action="store_true")
parser.add_argument("--patience", type=int,   default=150)
args = parser.parse_args()

CONTEXT_LEN = args.context


# ══════════════════════════════════════════════════════════════
# 1.  LOAD LABELS
# ══════════════════════════════════════════════════════════════
with open("labels.json", "r") as f:
    labels = json.load(f)

skills_list  = labels["skills"]
experiences  = labels["experiences"]   # now 5 buckets
companies    = labels["companies"]
educations   = labels["educations"]
locations    = labels["locations"]

skill_size      = len(skills_list)
experience_size = len(experiences)
companies_size  = len(companies)
education_size  = len(educations)
location_size   = len(locations)

print("=" * 56)
print("  Label sizes")
print("=" * 56)
print(f"  skills      : {skill_size}")
print(f"  experiences : {experience_size}  → {experiences}")
print(f"  companies   : {companies_size}")
print(f"  educations  : {education_size}")
print(f"  locations   : {location_size}")
print(f"  vocab size  : {VOCAB_SIZE}")
print(f"  context len : {CONTEXT_LEN}")
print()


# ══════════════════════════════════════════════════════════════
# 2.  SKILL ALIASES
#     Role keywords in queries → expanded skill set
# ══════════════════════════════════════════════════════════════
SKILL_ALIASES = {
    "devops"      : ["docker", "kubernetes", "terraform", "ansible",
                     "jenkins", "gitlab ci", "prometheus", "linux"],
    "frontend"    : ["react", "vue.js", "javascript", "html", "css",
                     "typescript", "angular"],
    "backend"     : ["python", "java", "node.js", "django", "spring",
                     "go", "rest api", "grpc"],
    "fullstack"   : ["react", "node.js", "python", "javascript",
                     "django", "postgresql"],
    "android"     : ["kotlin", "java", "android sdk", "retrofit"],
    "ios"         : ["swift", "objective-c", "xcode", "swiftui"],
    "cloud"       : ["aws", "azure", "gcp", "terraform",
                     "kubernetes", "docker"],
    "ml"          : ["python", "tensorflow", "pytorch",
                     "scikit-learn", "pandas", "numpy"],
    "data"        : ["python", "sql", "pandas", "spark",
                     "tableau", "power bi"],
    "security"    : ["linux", "penetration testing", "wireshark",
                     "metasploit", "firewalls"],
    "embedded"    : ["c", "c++", "rtos", "arm", "linux",
                     "firmware"],
}

def expand_skills(text: str, skill_vec: torch.Tensor) -> torch.Tensor:
    """Add alias skills if role keyword found in text."""
    text_lower = text.lower()
    for alias, skills in SKILL_ALIASES.items():
        if alias in text_lower:
            for skill in skills:
                if skill in skills_list:
                    skill_vec[skills_list.index(skill)] = 1.0
    return skill_vec


# ══════════════════════════════════════════════════════════════
# 3.  DATASET
# ══════════════════════════════════════════════════════════════
def skill_multihot(skill_str: str, text: str = "") -> torch.Tensor:
    vec    = torch.zeros(skill_size)
    tokens = [t.strip().lower() for t in skill_str.split(",")]
    for token in tokens:
        if token in skills_list:
            vec[skills_list.index(token)] = 1.0
        else:
            for word in token.split():
                if word in skills_list:
                    vec[skills_list.index(word)] = 1.0
    if text:
        vec = expand_skills(text, vec)
    return vec


def pad_or_truncate(ids: list, length: int) -> torch.Tensor:
    ids  = ids[:length]
    ids += [PAD_ID] * (length - len(ids))
    return torch.tensor(ids, dtype=torch.long)


class ResumeTextDataset(Dataset):
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.samples = []
        skipped = 0

        for i, entry in enumerate(raw):
            try:
                token_ids = encode(entry["text"])
                x         = pad_or_truncate(token_ids, CONTEXT_LEN)

                # pass text for alias expansion
                skill_vec = skill_multihot(entry["skills"], entry["text"])
                exp_id    = experiences.index(entry["experience"].strip().lower())
                comp_id   = companies.index(entry["companies"].strip().lower())
                edu_id    = educations.index(entry["education"].strip().lower())
                loc_id    = locations.index(entry["location"].strip().lower())

                self.samples.append((
                    x, skill_vec,
                    torch.tensor(exp_id,  dtype=torch.long),
                    torch.tensor(comp_id, dtype=torch.long),
                    torch.tensor(edu_id,  dtype=torch.long),
                    torch.tensor(loc_id,  dtype=torch.long),
                ))

            except ValueError as e:
                print(f"  [skip] Resume {i+1}: {e}")
                skipped += 1

        print(f"  Loaded : {len(self.samples)} resumes  |  Skipped: {skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


print("Loading dataset...")
full_dataset = ResumeTextDataset("labelled_resumes.json")

n_total = len(full_dataset)
n_val   = max(1, int(n_total * 0.20))
n_train = n_total - n_val

train_ds, val_ds = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False)

print(f"  Train : {n_train}  |  Val : {n_val}\n")


# ══════════════════════════════════════════════════════════════
# 4.  MODEL
# ══════════════════════════════════════════════════════════════
embed_dim  = 64
num_heads  = 4
num_layers = 2


class ResumeEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_emb    = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD_ID)
        self.position_emb = nn.Embedding(CONTEXT_LEN, embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.4,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head_skill = nn.Linear(embed_dim, skill_size)
        self.head_exp   = nn.Linear(embed_dim, experience_size)
        self.head_comp  = nn.Linear(embed_dim, companies_size)
        self.head_edu   = nn.Linear(embed_dim, education_size)
        self.head_loc   = nn.Linear(embed_dim, location_size)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_emb.weight,    std=0.02)
        nn.init.normal_(self.position_emb.weight, std=0.02)
        for m in [self.head_skill, self.head_exp,
                  self.head_comp, self.head_edu, self.head_loc]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B, T      = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        pad_mask  = (x == PAD_ID)

        out = self.token_emb(x) + self.position_emb(positions)
        out = self.blocks(out, src_key_padding_mask=pad_mask)

        mask_float = (~pad_mask).float().unsqueeze(-1)
        pooled     = (out * mask_float).sum(dim=1) / \
                     mask_float.sum(dim=1).clamp(min=1)

        return {
            "skill" : self.head_skill(pooled),
            "exp"   : self.head_exp  (pooled),
            "comp"  : self.head_comp (pooled),
            "edu"   : self.head_edu  (pooled),
            "loc"   : self.head_loc  (pooled),
        }

    @torch.no_grad()
    def predict_labels(self, text: str, threshold: float = 0.5):
        from tokenizer import encode, PAD_ID
        ids = encode(text)[:CONTEXT_LEN]
        ids += [PAD_ID] * (CONTEXT_LEN - len(ids))
        x = torch.tensor([ids], dtype=torch.long)

        self.eval()
        out = self.forward(x)

        skill_probs = torch.sigmoid(out["skill"].squeeze(0))
        skill_vec   = (skill_probs >= threshold).float()

        # apply alias expansion on query text too
        skill_vec = expand_skills(text, skill_vec)

        if skill_vec.sum() == 0:
            skill_vec[skill_probs.topk(3).indices] = 1.0

        detected_skills = [skills_list[i]
                           for i, v in enumerate(skill_vec) if v == 1.0]
        return {
            "skills"    : detected_skills,
            "experience": experiences[out["exp"].argmax(dim=-1).item()],
            "company"   : companies  [out["comp"].argmax(dim=-1).item()],
            "education" : educations [out["edu"].argmax(dim=-1).item()],
            "location"  : locations  [out["loc"].argmax(dim=-1).item()],
        }


# ══════════════════════════════════════════════════════════════
# 5.  LOSS  — skill weighted 3x, experience 2x
# ══════════════════════════════════════════════════════════════

def compute_loss(logits, skill_vec, exp_id, comp_id, edu_id, loc_id):
    l_skill = F.binary_cross_entropy_with_logits(logits["skill"], skill_vec)
    l_exp   = F.cross_entropy(logits["exp"],  exp_id,  label_smoothing=0.1)
    l_comp  = F.cross_entropy(logits["comp"], comp_id, label_smoothing=0.1)
    l_edu   = F.cross_entropy(logits["edu"],  edu_id,  label_smoothing=0.1)
    l_loc   = F.cross_entropy(logits["loc"],  loc_id,  label_smoothing=0.1)

    total = 3.0*l_skill + 2.0*l_exp + 1.0*l_comp + 1.0*l_edu + 1.0*l_loc
    return total, {
        "skill": l_skill.item(), "exp": l_exp.item(),
        "comp" : l_comp.item(),  "edu": l_edu.item(),
        "loc"  : l_loc.item(),
    }

# ══════════════════════════════════════════════════════════════
# 6.  SETUP
# ══════════════════════════════════════════════════════════════
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

model     = ResumeEncoder().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=1e-5
)

print(f"Params : {sum(p.numel() for p in model.parameters()):,}\n")

CKPT_PATH        = "best_resume_encoder.pth"
best_val_loss    = float("inf")
patience_counter = 0
start_epoch      = 1

if args.resume and os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch   = ckpt["epoch"] + 1
    best_val_loss = ckpt["best_val_loss"]
    print(f"  Resumed from epoch {ckpt['epoch']}  "
          f"|  best_val_loss={best_val_loss:.4f}\n")


# ══════════════════════════════════════════════════════════════
# 7.  TRAINING LOOP
# ══════════════════════════════════════════════════════════════
def run_epoch(loader, train=True):
    model.train(train)
    total       = 0.0
    head_totals = {"skill":0., "exp":0., "comp":0., "edu":0., "loc":0.}

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, skill_vec, exp_id, comp_id, edu_id, loc_id in loader:
            x         = x.to(device)
            skill_vec = skill_vec.to(device)
            exp_id    = exp_id.to(device)
            comp_id   = comp_id.to(device)
            edu_id    = edu_id.to(device)
            loc_id    = loc_id.to(device)

            logits = model(x)
            loss, heads = compute_loss(
                logits, skill_vec, exp_id, comp_id, edu_id, loc_id)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total += loss.item()
            for k in head_totals:
                head_totals[k] += heads[k]

    n = len(loader)
    return total / n, {k: v / n for k, v in head_totals.items()}


print(f"{'Epoch':>6}  {'Train':>8}  {'Val':>8}  "
      f"{'skill':>7}  {'exp':>7}  {'comp':>7}  {'edu':>7}  {'loc':>7}  {'LR':>9}")
print("-" * 90)

for epoch in range(start_epoch, args.epochs + 1):
    train_loss, _         = run_epoch(train_loader, train=True)
    val_loss,   val_heads = run_epoch(val_loader,   train=False)

    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]

    if epoch % 25 == 0 or epoch == 1:
        print(
            f"{epoch:>6}  {train_loss:>8.4f}  {val_loss:>8.4f}"
            f"  {val_heads['skill']:>7.4f}"
            f"  {val_heads['exp']:>7.4f}"
            f"  {val_heads['comp']:>7.4f}"
            f"  {val_heads['edu']:>7.4f}"
            f"  {val_heads['loc']:>7.4f}"
            f"  {current_lr:>9.2e}"
        )

    if val_loss < best_val_loss:
        best_val_loss    = val_loss
        patience_counter = 0
        torch.save({
            "epoch"        : epoch,
            "model"        : model.state_dict(),
            "optimizer"    : optimizer.state_dict(),
            "scheduler"    : scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "context_len"  : CONTEXT_LEN,
            "embed_dim"    : embed_dim,
            "vocab_size"   : VOCAB_SIZE,
        }, CKPT_PATH)
        print(f"  ✓ Best model saved at epoch {epoch}  "
              f"val_loss={best_val_loss:.4f}")
    else:
        patience_counter += 1

    if patience_counter >= args.patience:
        print(f"\n  Early stop: no improvement for {args.patience} epochs.")
        break


# ══════════════════════════════════════════════════════════════
# 8.  SAVE + SANITY CHECK
# ══════════════════════════════════════════════════════════════
torch.save(model.state_dict(), "resume_encoder.pth")
print("\nFinal weights   → resume_encoder.pth")
print(f"Best checkpoint → {CKPT_PATH}  (val_loss={best_val_loss:.4f})")

print("\n── Sanity check ──────────────────────────────────────")
with open("labelled_resumes.json", "r", encoding="utf-8") as f:
    sample = json.load(f)[0]

pred = model.predict_labels(sample["text"])
print(f"  Text     : {sample['text'][:80]}...")
print(f"  Predicted skills     : {pred['skills']}")
print(f"  Predicted experience : {pred['experience']}")
print(f"  Predicted company    : {pred['company']}")
print(f"  Predicted education  : {pred['education']}")
print(f"  Predicted location   : {pred['location']}")
print(f"\n  Actual skills        : {sample['skills']}")
print(f"  Actual experience    : {sample['experience']}")
print(f"  Actual company       : {sample['companies']}")
print(f"  Actual education     : {sample['education']}")
print(f"  Actual location      : {sample['location']}")