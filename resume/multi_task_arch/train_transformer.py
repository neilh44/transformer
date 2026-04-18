"""
train_transformer.py  —  Upgraded ResumeTransformer trainer
============================================================
Improvements over train.py:
  1. DataLoader with batch_size=32  (10-20x faster than loop-per-sample)
  2. Multi-hot skill vector via nn.Linear (BCE loss)
  3. 80/20 train/val split — val loss printed every epoch
  4. CosineAnnealingLR scheduler — avoids plateau stagnation
  5. Best-model checkpoint (saves only when val loss improves)
  6. Resume training from checkpoint via --resume flag
  7. Early stopping (patience=150) — stops before 2000 if converged
  8. Per-head loss logging — tells you WHICH feature is struggling
  9. Skill multi-hot handles multi-word skills ("SQL Server", "ASP.NET")

Usage:
  python train_transformer.py                  # fresh train
  python train_transformer.py --resume         # continue from best_model.pth
  python train_transformer.py --epochs 3000    # override epoch count
"""

import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split


# ══════════════════════════════════════════════════════════════
# 0.  ARGS
# ══════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--epochs",  type=int,  default=2000)
parser.add_argument("--batch",   type=int,  default=32)
parser.add_argument("--lr",      type=float,default=1e-3)
parser.add_argument("--embed",   type=int,  default=32)
parser.add_argument("--resume",  action="store_true",
                    help="Resume from best_resume_model.pth if it exists")
parser.add_argument("--patience",type=int,  default=150,
                    help="Early-stop patience (epochs without val improvement)")
args = parser.parse_args()


# ══════════════════════════════════════════════════════════════
# 1.  LOAD LABELS
# ══════════════════════════════════════════════════════════════
with open("labels.json", "r") as f:
    labels = json.load(f)

skills_list  = labels["skills"]      # 290 skills
experiences  = labels["experiences"] # 179 experience strings
companies    = labels["companies"]   # 30  companies
educations   = labels["educations"]  # 107 educations
locations    = labels["locations"]   # 29  locations

skill_size      = len(skills_list)
experience_size = len(experiences)
companies_size  = len(companies)
education_size  = len(educations)
location_size   = len(locations)

print("=" * 56)
print("  Label sizes loaded from labels.json")
print("=" * 56)
print(f"  skills      : {skill_size}")
print(f"  experiences : {experience_size}")
print(f"  companies   : {companies_size}")
print(f"  educations  : {education_size}")
print(f"  locations   : {location_size}")
print()


# ══════════════════════════════════════════════════════════════
# 2.  DATASET
# ══════════════════════════════════════════════════════════════
def skill_multihot(skill_str: str) -> torch.Tensor:
    """
    Convert comma-separated skill string → 290-dim multi-hot float tensor.

    Handles:
      - Multi-word skills: "SQL Server" stored as-is in skills_list
      - Extra whitespace, mixed case
      - Skills not found in skills_list are silently ignored
    """
    vec = torch.zeros(skill_size)
    tokens = [t.strip().lower() for t in skill_str.split(",")]
    for token in tokens:
        if token in skills_list:
            vec[skills_list.index(token)] = 1.0
        else:
            # fallback: try matching individual words
            # e.g. if skills_list has "sql" and "server" separately
            for word in token.split():
                if word in skills_list:
                    vec[skills_list.index(word)] = 1.0
    return vec


class ResumeDataset(Dataset):
    """
    Each item: (skill_vec [290], exp_id, comp_id, edu_id, loc_id)
    """
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.samples = []
        skipped = 0

        for i, entry in enumerate(raw):
            try:
                skill_vec = skill_multihot(entry["skills"])

                exp_id  = experiences.index(entry["experience"].strip().lower())
                comp_id = companies.index(entry["companies"].strip().lower())
                edu_id  = educations.index(entry["education"].strip().lower())
                loc_id  = locations.index(entry["location"].strip().lower())

                self.samples.append((skill_vec, exp_id, comp_id, edu_id, loc_id))

            except ValueError as e:
                print(f"  [skip] Resume {i+1}: {e}")
                skipped += 1

        print(f"  Loaded : {len(self.samples)} resumes  |  Skipped: {skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        skill_vec, exp_id, comp_id, edu_id, loc_id = self.samples[idx]
        return (
            skill_vec,
            torch.tensor(exp_id,  dtype=torch.long),
            torch.tensor(comp_id, dtype=torch.long),
            torch.tensor(edu_id,  dtype=torch.long),
            torch.tensor(loc_id,  dtype=torch.long),
        )


print("Loading dataset...")
full_dataset = ResumeDataset("labelled_resumes.json")

# 80 / 20 split
n_total = len(full_dataset)
n_val   = max(1, int(n_total * 0.20))
n_train = n_total - n_val
train_ds, val_ds = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  drop_last=False)
val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, drop_last=False)

print(f"  Train : {n_train}  |  Val : {n_val}")
print()


# ══════════════════════════════════════════════════════════════
# 3.  MODEL
# ══════════════════════════════════════════════════════════════
embed_dim    = args.embed
num_heads    = 2
num_layers   = 2
num_features = 5   # [skill_proj, exp, company, edu, loc]


class ResumeTransformer(nn.Module):
    """
    Takes 5 features per resume:
      skill_vec : float (B, skill_size) — multi-hot
      exp_id    : long  (B,)
      comp_id   : long  (B,)
      edu_id    : long  (B,)
      loc_id    : long  (B,)

    Outputs per-head logits (used for loss) and encode() for retrieval.
    """
    def __init__(self):
        super().__init__()

        # skill: multi-hot 290-dim → embed_dim via Linear
        self.skill_proj     = nn.Linear(skill_size, embed_dim, bias=False)

        # other features: standard lookup embeddings
        self.experience_emb = nn.Embedding(experience_size, embed_dim)
        self.companies_emb  = nn.Embedding(companies_size,  embed_dim)
        self.education_emb  = nn.Embedding(education_size,  embed_dim)
        self.location_emb   = nn.Embedding(location_size,   embed_dim)

        self.position_emb   = nn.Embedding(num_features, embed_dim)

        # Transformer encoder blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,          # Pre-LN: more stable training
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Per-feature output heads (reconstruction objective)
        self.head_skill = nn.Linear(embed_dim, skill_size)   # BCE
        self.head_exp   = nn.Linear(embed_dim, experience_size)
        self.head_comp  = nn.Linear(embed_dim, companies_size)
        self.head_edu   = nn.Linear(embed_dim, education_size)
        self.head_loc   = nn.Linear(embed_dim, location_size)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def _build_sequence(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        """
        Builds (B, 5, embed_dim) sequence from mixed input types.
        """
        B = skill_vec.size(0)
        positions = torch.arange(num_features, device=skill_vec.device)

        # (B, embed_dim) each
        s = self.skill_proj(skill_vec)
        e = self.experience_emb(exp_id)
        c = self.companies_emb(comp_id)
        d = self.education_emb(edu_id)
        l = self.location_emb(loc_id)

        # Stack → (B, 5, embed_dim)
        seq = torch.stack([s, e, c, d, l], dim=1)
        seq = seq + self.position_emb(positions).unsqueeze(0)  # broadcast

        return seq

    def forward(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        seq = self._build_sequence(skill_vec, exp_id, comp_id, edu_id, loc_id)
        out = self.blocks(seq)   # (B, 5, embed_dim)

        return {
            "skill" : self.head_skill(out[:, 0, :]),   # (B, skill_size)
            "exp"   : self.head_exp  (out[:, 1, :]),   # (B, experience_size)
            "comp"  : self.head_comp (out[:, 2, :]),   # (B, companies_size)
            "edu"   : self.head_edu  (out[:, 3, :]),   # (B, education_size)
            "loc"   : self.head_loc  (out[:, 4, :]),   # (B, location_size)
        }

    @torch.no_grad()
    def encode(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        """
        Return 32-dim L2-normalised dense vector for retrieval.
        Used by pipeline.py at search time.
        """
        seq = self._build_sequence(skill_vec, exp_id, comp_id, edu_id, loc_id)
        out = self.blocks(seq)                   # (B, 5, 32)
        vec = out.mean(dim=1)                    # (B, 32)
        return F.normalize(vec, p=2, dim=-1)     # unit-normalised


# ══════════════════════════════════════════════════════════════
# 4.  LOSS FUNCTION
# ══════════════════════════════════════════════════════════════
def compute_loss(logits: dict, skill_vec, exp_id, comp_id, edu_id, loc_id):
    """
    Returns total loss + per-head losses for logging.
    """
    l_skill = F.binary_cross_entropy_with_logits(logits["skill"], skill_vec)
    l_exp   = F.cross_entropy(logits["exp"],  exp_id)
    l_comp  = F.cross_entropy(logits["comp"], comp_id)
    l_edu   = F.cross_entropy(logits["edu"],  edu_id)
    l_loc   = F.cross_entropy(logits["loc"],  loc_id)

    total = l_skill + l_exp + l_comp + l_edu + l_loc
    return total, {
        "skill": l_skill.item(),
        "exp"  : l_exp.item(),
        "comp" : l_comp.item(),
        "edu"  : l_edu.item(),
        "loc"  : l_loc.item(),
    }


# ══════════════════════════════════════════════════════════════
# 5.  SETUP TRAINING
# ══════════════════════════════════════════════════════════════
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

model = ResumeTransformer().to(device)
print(f"Params : {sum(p.numel() for p in model.parameters()):,}\n")

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

# CosineAnnealingLR: smoothly decays LR to near-zero then restarts
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=1e-5
)

# Resume from checkpoint
start_epoch  = 1
best_val_loss = float("inf")
patience_counter = 0
CKPT_PATH = "best_resume_model.pth"

if args.resume and os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch   = ckpt["epoch"] + 1
    best_val_loss = ckpt["best_val_loss"]
    print(f"  Resumed from epoch {ckpt['epoch']}  |  best_val_loss={best_val_loss:.4f}\n")


# ══════════════════════════════════════════════════════════════
# 6.  TRAINING LOOP
# ══════════════════════════════════════════════════════════════
def run_epoch(loader, train=True):
    model.train(train)
    total, head_totals = 0.0, {"skill":0., "exp":0., "comp":0., "edu":0., "loc":0.}

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for skill_vec, exp_id, comp_id, edu_id, loc_id in loader:
            skill_vec = skill_vec.to(device)
            exp_id    = exp_id.to(device)
            comp_id   = comp_id.to(device)
            edu_id    = edu_id.to(device)
            loc_id    = loc_id.to(device)

            logits = model(skill_vec, exp_id, comp_id, edu_id, loc_id)
            loss, heads = compute_loss(logits, skill_vec, exp_id, comp_id, edu_id, loc_id)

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


print(f"{'Epoch':>6}  {'Train':>8}  {'Val':>8}  {'skill':>7}  {'exp':>7}  {'comp':>7}  {'edu':>7}  {'loc':>7}  {'LR':>9}")
print("-" * 90)

for epoch in range(start_epoch, args.epochs + 1):
    train_loss, _          = run_epoch(train_loader, train=True)
    val_loss,   val_heads  = run_epoch(val_loader,   train=False)

    scheduler.step()
    current_lr = scheduler.get_last_lr()[0]

    # ── print every 25 epochs ─────────────────────────────────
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

    # ── save best checkpoint ──────────────────────────────────
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save({
            "epoch"         : epoch,
            "model"         : model.state_dict(),
            "optimizer"     : optimizer.state_dict(),
            "scheduler"     : scheduler.state_dict(),
            "best_val_loss" : best_val_loss,
            "label_sizes"   : {
                "skill_size"     : skill_size,
                "experience_size": experience_size,
                "companies_size" : companies_size,
                "education_size" : education_size,
                "location_size"  : location_size,
                "embed_dim"      : embed_dim,
            }
        }, CKPT_PATH)
        print(f"  ✓ Best model saved at epoch {epoch}  val_loss={best_val_loss:.4f}")
    else:
        patience_counter += 1

    # ── early stopping ────────────────────────────────────────
    if patience_counter >= args.patience:
        print(f"\n  Early stop: no val improvement for {args.patience} epochs.")
        break


# ══════════════════════════════════════════════════════════════
# 7.  FINAL SAVE  (always save last weights too)
# ══════════════════════════════════════════════════════════════
torch.save(model.state_dict(), "resume_model.pth")
print("\nFinal weights saved → resume_model.pth")
print(f"Best checkpoint    → {CKPT_PATH}  (val_loss={best_val_loss:.4f})")
print("\nDone. Use best_resume_model.pth['model'] in pipeline.py for best results.")