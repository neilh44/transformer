"""
train_transformer.py — Train ResumeTransformer
================================================
Usage:
  python train_transformer.py
  python train_transformer.py --resume
  python train_transformer.py --epochs 3000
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
parser.add_argument("--epochs",   type=int,   default=2000)
parser.add_argument("--batch",    type=int,   default=32)
parser.add_argument("--lr",       type=float, default=1e-3)
parser.add_argument("--embed",    type=int,   default=32)
parser.add_argument("--resume",   action="store_true")
parser.add_argument("--patience", type=int,   default=150)
args = parser.parse_args()


# ══════════════════════════════════════════════════════════════
# 1.  LOAD LABELS
# ══════════════════════════════════════════════════════════════
with open("labels.json", "r") as f:
    labels = json.load(f)

skills_list  = labels["skills"]
experiences  = labels["experiences"]   # 5 buckets after normalizer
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
print()


# ══════════════════════════════════════════════════════════════
# 2.  SKILL ALIASES  (same as encoder_train.py)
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
    "embedded"    : ["c", "c++", "rtos", "arm", "linux", "firmware"],
}

def expand_skills(text: str, skill_vec: torch.Tensor) -> torch.Tensor:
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


class ResumeDataset(Dataset):
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.samples = []
        skipped = 0

        for i, entry in enumerate(raw):
            try:
                skill_vec = skill_multihot(entry["skills"], entry.get("text", ""))
                exp_id    = experiences.index(entry["experience"].strip().lower())
                comp_id   = companies.index(entry["companies"].strip().lower())
                edu_id    = educations.index(entry["education"].strip().lower())
                loc_id    = locations.index(entry["location"].strip().lower())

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

n_total = len(full_dataset)
n_val   = max(1, int(n_total * 0.20))
n_train = n_total - n_val
train_ds, val_ds = random_split(
    full_dataset, [n_train, n_val],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=args.batch,
                          shuffle=True,  drop_last=False)
val_loader   = DataLoader(val_ds,   batch_size=args.batch,
                          shuffle=False, drop_last=False)

print(f"  Train : {n_train}  |  Val : {n_val}\n")


# ══════════════════════════════════════════════════════════════
# 4.  MODEL
# ══════════════════════════════════════════════════════════════
embed_dim    = args.embed
num_heads    = 2
num_layers   = 2
num_features = 5


class ResumeTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # skill: multi-hot → embed via Linear (bias=False matches pipeline)
        self.skill_proj     = nn.Linear(skill_size, embed_dim, bias=False)

        self.experience_emb = nn.Embedding(experience_size, embed_dim)
        self.companies_emb  = nn.Embedding(companies_size,  embed_dim)
        self.education_emb  = nn.Embedding(education_size,  embed_dim)
        self.location_emb   = nn.Embedding(location_size,   embed_dim)
        self.position_emb   = nn.Embedding(num_features,    embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def _build_sequence(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        positions = torch.arange(num_features, device=skill_vec.device)
        seq = torch.stack([
            self.skill_proj(skill_vec),
            self.experience_emb(exp_id),
            self.companies_emb(comp_id),
            self.education_emb(edu_id),
            self.location_emb(loc_id),
        ], dim=1)                                          # (B, 5, embed)
        seq = seq + self.position_emb(positions).unsqueeze(0)
        return seq

    def forward(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        seq = self._build_sequence(skill_vec, exp_id, comp_id, edu_id, loc_id)
        out = self.blocks(seq)
        return {
            "skill" : self.head_skill(out[:, 0, :]),
            "exp"   : self.head_exp  (out[:, 1, :]),
            "comp"  : self.head_comp (out[:, 2, :]),
            "edu"   : self.head_edu  (out[:, 3, :]),
            "loc"   : self.head_loc  (out[:, 4, :]),
        }

    @torch.no_grad()
    def encode(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        seq = self._build_sequence(skill_vec, exp_id, comp_id, edu_id, loc_id)
        out = self.blocks(seq)
        vec = out.mean(dim=1)
        return F.normalize(vec, p=2, dim=-1)


# ══════════════════════════════════════════════════════════════
# 5.  LOSS  — skill weighted 3x, experience 2x
# ══════════════════════════════════════════════════════════════
def compute_loss(logits, skill_vec, exp_id, comp_id, edu_id, loc_id):
    l_skill = F.binary_cross_entropy_with_logits(logits["skill"], skill_vec)
    l_exp   = F.cross_entropy(logits["exp"],  exp_id)
    l_comp  = F.cross_entropy(logits["comp"], comp_id)
    l_edu   = F.cross_entropy(logits["edu"],  edu_id)
    l_loc   = F.cross_entropy(logits["loc"],  loc_id)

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

model     = ResumeTransformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=1e-5
)

print(f"Params : {sum(p.numel() for p in model.parameters()):,}\n")

CKPT_PATH        = "best_resume_model.pth"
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
        for skill_vec, exp_id, comp_id, edu_id, loc_id in loader:
            skill_vec = skill_vec.to(device)
            exp_id    = exp_id.to(device)
            comp_id   = comp_id.to(device)
            edu_id    = edu_id.to(device)
            loc_id    = loc_id.to(device)

            logits = model(skill_vec, exp_id, comp_id, edu_id, loc_id)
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
            "label_sizes"  : {
                "skill_size"     : skill_size,
                "experience_size": experience_size,
                "companies_size" : companies_size,
                "education_size" : education_size,
                "location_size"  : location_size,
                "embed_dim"      : embed_dim,
            }
        }, CKPT_PATH)
        print(f"  ✓ Best model saved at epoch {epoch}  "
              f"val_loss={best_val_loss:.4f}")
    else:
        patience_counter += 1

    if patience_counter >= args.patience:
        print(f"\n  Early stop: no improvement for {args.patience} epochs.")
        break


# ══════════════════════════════════════════════════════════════
# 8.  FINAL SAVE
# ══════════════════════════════════════════════════════════════
torch.save(model.state_dict(), "resume_model.pth")
print("\nFinal weights saved → resume_model.pth")
print(f"Best checkpoint    → {CKPT_PATH}  (val_loss={best_val_loss:.4f})")
print("\nDone. Run: python pipeline.py --resumes labelled_resumes.json --topk 5")