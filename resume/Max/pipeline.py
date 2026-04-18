"""
pipeline.py — Recruiter Resume Search Pipeline
"""

import os
import json
import warnings
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import encode, VOCAB_SIZE, PAD_ID

warnings.filterwarnings("ignore", message="enable_nested_tensor")


# ══════════════════════════════════════════════════════════════
# 0.  PATHS
# ══════════════════════════════════════════════════════════════
ENCODER_PATH     = "best_resume_encoder.pth"
TRANSFORMER_PATH = "best_resume_model.pth"
LABELS_PATH      = "labels.json"


# ══════════════════════════════════════════════════════════════
# 1.  LOAD LABELS
# ══════════════════════════════════════════════════════════════
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

skills_list  = labels["skills"]
experiences  = labels["experiences"]
companies    = labels["companies"]
educations   = labels["educations"]
locations    = labels["locations"]

skill_size      = len(skills_list)
experience_size = len(experiences)
companies_size  = len(companies)
education_size  = len(educations)
location_size   = len(locations)

print(f"  skills:{skill_size}  exp:{experience_size}  "
      f"companies:{companies_size}  edu:{education_size}  loc:{location_size}")


# ══════════════════════════════════════════════════════════════
# 2.  SKILL ALIASES  (must match encoder_train.py)
# ══════════════════════════════════════════════════════════════
SKILL_ALIASES = {
    "devops"   : ["docker", "kubernetes", "terraform", "ansible",
                  "jenkins", "gitlab ci", "prometheus", "linux"],
    "frontend" : ["react", "vue.js", "javascript", "html", "css",
                  "typescript", "angular"],
    "backend"  : ["python", "java", "node.js", "django", "spring",
                  "go", "rest api", "grpc"],
    "fullstack": ["react", "node.js", "python", "javascript",
                  "django", "postgresql"],
    "android"  : ["kotlin", "java", "android sdk", "retrofit"],
    "ios"      : ["swift", "objective-c", "xcode", "swiftui"],
    "cloud"    : ["aws", "azure", "gcp", "terraform",
                  "kubernetes", "docker"],
    "ml"       : ["python", "tensorflow", "pytorch",
                  "scikit-learn", "pandas", "numpy"],
    "data"     : ["python", "sql", "pandas", "spark",
                  "tableau", "power bi"],
    "security" : ["linux", "penetration testing", "wireshark",
                  "metasploit", "firewalls"],
    "embedded" : ["c", "c++", "rtos", "arm", "linux", "firmware"],
}

def expand_skills(text: str, skill_vec: torch.Tensor) -> torch.Tensor:
    # use word boundary matching to avoid partial matches
    import re
    words = set(re.findall(r'\b\w+\b', text.lower()))
    for alias, skills in SKILL_ALIASES.items():
        if alias in words:   # exact word match only
            for skill in skills:
                if skill in skills_list:
                    skill_vec[skills_list.index(skill)] = 1.0
    return skill_vec

# ══════════════════════════════════════════════════════════════
# 3.  RESUME ENCODER
#     !! embed_dim=64, num_layers=2 — must match encoder_train.py !!
# ══════════════════════════════════════════════════════════════
CONTEXT_LEN    = 128
embed_dim_enc  = 64     # ← was 128, changed to match trained checkpoint
num_heads_enc  = 4
num_layers_enc = 2      # ← was 4, changed to match trained checkpoint


class ResumeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb    = nn.Embedding(VOCAB_SIZE, embed_dim_enc, padding_idx=PAD_ID)
        self.position_emb = nn.Embedding(CONTEXT_LEN, embed_dim_enc)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim_enc,
            nhead=num_heads_enc,
            dim_feedforward=embed_dim_enc * 4,
            dropout=0.4,       # ← match encoder_train.py
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers_enc)

        self.head_skill = nn.Linear(embed_dim_enc, skill_size)
        self.head_exp   = nn.Linear(embed_dim_enc, experience_size)
        self.head_comp  = nn.Linear(embed_dim_enc, companies_size)
        self.head_edu   = nn.Linear(embed_dim_enc, education_size)
        self.head_loc   = nn.Linear(embed_dim_enc, location_size)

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


# ══════════════════════════════════════════════════════════════
# 4.  RESUME TRANSFORMER
#     embed_dim=32, num_layers=2 — matches train_transformer.py
# ══════════════════════════════════════════════════════════════
embed_dim_rt  = 32
num_heads_rt  = 2
num_layers_rt = 2
num_features  = 5


class ResumeTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.skill_proj     = nn.Linear(skill_size, embed_dim_rt, bias=False)
        self.experience_emb = nn.Embedding(experience_size, embed_dim_rt)
        self.companies_emb  = nn.Embedding(companies_size,  embed_dim_rt)
        self.education_emb  = nn.Embedding(education_size,  embed_dim_rt)
        self.location_emb   = nn.Embedding(location_size,   embed_dim_rt)
        self.position_emb   = nn.Embedding(num_features,    embed_dim_rt)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim_rt,
            nhead=num_heads_rt,
            dim_feedforward=embed_dim_rt * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers_rt)

        self.head_skill = nn.Linear(embed_dim_rt, skill_size)
        self.head_exp   = nn.Linear(embed_dim_rt, experience_size)
        self.head_comp  = nn.Linear(embed_dim_rt, companies_size)
        self.head_edu   = nn.Linear(embed_dim_rt, education_size)
        self.head_loc   = nn.Linear(embed_dim_rt, location_size)

    def _build_sequence(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        positions = torch.arange(num_features, device=skill_vec.device)
        seq = torch.stack([
            self.skill_proj(skill_vec),
            self.experience_emb(exp_id),
            self.companies_emb(comp_id),
            self.education_emb(edu_id),
            self.location_emb(loc_id),
        ], dim=1)
        seq = seq + self.position_emb(positions).unsqueeze(0)
        return seq

    def encode(self, skill_vec, exp_id, comp_id, edu_id, loc_id):
        # handle unbatched inputs
        if skill_vec.dim() == 1:
            skill_vec = skill_vec.unsqueeze(0)
        if exp_id.dim() == 0:
            exp_id  = exp_id.unsqueeze(0)
            comp_id = comp_id.unsqueeze(0)
            edu_id  = edu_id.unsqueeze(0)
            loc_id  = loc_id.unsqueeze(0)

        seq = self._build_sequence(skill_vec, exp_id, comp_id, edu_id, loc_id)
        out = self.blocks(seq)
        vec = out.mean(dim=1)
        return F.normalize(vec, p=2, dim=-1)


# ══════════════════════════════════════════════════════════════
# 5.  HELPERS
# ══════════════════════════════════════════════════════════════
def text_to_tokens(text: str) -> torch.Tensor:
    ids  = encode(text)[:CONTEXT_LEN]
    ids += [PAD_ID] * (CONTEXT_LEN - len(ids))
    return torch.tensor([ids], dtype=torch.long)


def logits_to_multihot(skill_logits: torch.Tensor,
                        text: str = "",
                        threshold: float = 0.5) -> torch.Tensor:
    probs = torch.sigmoid(skill_logits.squeeze(0))
    vec   = (probs >= threshold).float()
    # apply alias expansion on top of model predictions
    if text:
        vec = expand_skills(text, vec)
    if vec.sum() == 0:
        vec[probs.topk(3).indices] = 1.0
    return vec


def label_names(skill_vec, exp_id, comp_id, edu_id, loc_id) -> dict:
    detected = [skills_list[i] for i, v in enumerate(skill_vec) if v == 1.0]
    return {
        "skills"    : ", ".join(detected) if detected else "unknown",
        "experience": experiences[exp_id],
        "company"   : companies[comp_id],
        "education" : educations[edu_id],
        "location"  : locations[loc_id],
    }


def load_checkpoint(path: str, model: nn.Module, label: str) -> nn.Module:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")

    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        val = ckpt.get("best_val_loss", "?")
        ep  = ckpt.get("epoch", "?")
        print(f"✓  {label} loaded  (val_loss={val}  epoch={ep})")
    else:
        model.load_state_dict(ckpt)
        print(f"✓  {label} loaded  (raw state_dict)")

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════
# 6.  PIPELINE
# ══════════════════════════════════════════════════════════════
class RecruitPipeline:
    def __init__(self):
        self.encoder     = load_checkpoint(ENCODER_PATH,
                                           ResumeEncoder(),     "ResumeEncoder")
        self.transformer = load_checkpoint(TRANSFORMER_PATH,
                                           ResumeTransformer(), "ResumeTransformer")
        self.store: list = []

    def _text_to_labels(self, text: str) -> tuple:
        x = text_to_tokens(text)
        with torch.no_grad():
            out = self.encoder(x)
        # pass original text for alias expansion
        skill_vec = logits_to_multihot(out["skill"], text=text)
        return (
            skill_vec,
            out["exp"].argmax(dim=-1).item(),
            out["comp"].argmax(dim=-1).item(),
            out["edu"].argmax(dim=-1).item(),
            out["loc"].argmax(dim=-1).item(),
        )

    def _labels_to_vector(self, labels_tuple: tuple) -> torch.Tensor:
        skill_vec, exp_id, comp_id, edu_id, loc_id = labels_tuple
        with torch.no_grad():
            vec = self.transformer.encode(
                skill_vec,
                torch.tensor(exp_id),
                torch.tensor(comp_id),
                torch.tensor(edu_id),
                torch.tensor(loc_id),
            )
        return vec.squeeze(0)

    def index_json(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        print(f"\nIndexing {len(data)} resume(s) from '{path}'...\n")
        for entry in data:
            name         = entry.get("name", entry["text"][:30].replace(" ", "_"))
            labels_tuple = self._text_to_labels(entry["text"])
            vec          = self._labels_to_vector(labels_tuple)
            meta         = label_names(*labels_tuple)

            self.store.append({
                "name"      : name,
                "vector"    : vec,
                "skill_vec" : labels_tuple[0],   # for jaccard bonus
                **meta
            })
            print(f"  indexed: {name[:35]:35s} "
                  f"skills={meta['skills'][:35]:35s} "
                  f"exp={meta['experience']:8s} "
                  f"loc={meta['location']}")

        print(f"\nVector store ready — {len(self.store)} resume(s) indexed.\n")

    def index_folder(self, folder: str):
        files = sorted(f for f in os.listdir(folder) if f.endswith(".txt"))
        if not files:
            print(f"  No .txt files found in '{folder}'")
            return
        print(f"\nIndexing {len(files)} resume(s) from '{folder}'...\n")
        for fname in files:
            name = os.path.splitext(fname)[0]
            with open(os.path.join(folder, fname), "r", encoding="utf-8") as f:
                text = f.read()
            labels_tuple = self._text_to_labels(text)
            vec          = self._labels_to_vector(labels_tuple)
            meta         = label_names(*labels_tuple)
            self.store.append({
                "name"     : name,
                "vector"   : vec,
                "skill_vec": labels_tuple[0],
                **meta
            })
            print(f"  indexed: {name[:35]:35s} "
                  f"skills={meta['skills'][:35]:35s} "
                  f"loc={meta['location']}")

        print(f"\nVector store ready — {len(self.store)} resume(s) indexed.\n")

    def search(self, query: str, top_k: int = 3) -> list:
        labels_tuple = self._text_to_labels(query)
        q_vec        = self._labels_to_vector(labels_tuple)
        q_skill_vec  = labels_tuple[0]
        q_meta       = label_names(*labels_tuple)

        print(f"\n  Query parsed →")
        print(f"    Skills     : {q_meta['skills'][:70]}")
        print(f"    Experience : {q_meta['experience']}")
        print(f"    Location   : {q_meta['location']}")

        results = []
        for entry in self.store:
            # base vector similarity
            vec_score = F.cosine_similarity(
                q_vec.unsqueeze(0),
                entry["vector"].unsqueeze(0),
                dim=1
            ).item()

            # jaccard skill overlap bonus
            r_skill_vec  = entry.get("skill_vec", None)
            skill_bonus  = 0.0
            if r_skill_vec is not None:
                intersection = (q_skill_vec * r_skill_vec).sum().item()
                union        = ((q_skill_vec + r_skill_vec) > 0).float().sum().item()
                skill_bonus  = intersection / union if union > 0 else 0.0

            # experience match bonus
            exp_bonus = 0.2 if q_meta["experience"] == entry["experience"] else 0.0

            # combined score: 50% vector, 40% skill overlap, 10% experience
            score = 0.5*vec_score + 0.4*skill_bonus + 0.1*exp_bonus

            results.append({**entry, "score": score})

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_k]


# ══════════════════════════════════════════════════════════════
# 7.  MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recruiter Resume Search")
    parser.add_argument("--resumes", default="labelled_resumes.json")
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    print("=" * 62)
    print("   RECRUITER RESUME SEARCH  —  End-to-End Pipeline")
    print("=" * 62)

    pipe = RecruitPipeline()

    if args.resumes.endswith(".json"):
        pipe.index_json(args.resumes)
    else:
        pipe.index_folder(args.resumes)

    print("Paste a job description or type a query to search.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query / JD : ").strip()
        if not query or query.lower() == "exit":
            break

        results = pipe.search(query, top_k=args.topk)

        print(f"\n  Top {len(results)} Match(es):")
        print("  " + "─" * 60)
        for i, r in enumerate(results, 1):
            print(f"  {i}.  {r['name']}")
            print(f"       Skills     : {r['skills'][:60]}")
            print(f"       Experience : {r['experience']}")
            print(f"       Company    : {r['company']}")
            print(f"       Education  : {r['education']}")
            print(f"       Location   : {r['location']}")
            print(f"       Score      : {r['score']:.4f}")
            print()