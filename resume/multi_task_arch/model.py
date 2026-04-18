import torch
import torch.nn as nn
import json

with open("labels.json", "r") as f:
    labels = json.load(f)

skill_size      = len(labels["skills"])       # 30
experience_size = len(labels["experiences"])  # 2
companies_size  = len(labels["companies"])    # 3
education_size  = len(labels["educations"])   # 3
location_size   = len(labels["locations"])    # 3

# order: [skill, experience, company, education, location]
VOCAB_SIZES = [skill_size, experience_size, companies_size, education_size, location_size]

embed_dim    = 32
num_heads    = 2
num_layers   = 2
num_features = 5


class ResumeTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim)
            for vocab_size in VOCAB_SIZES
        ])

        self.position_emb = nn.Embedding(num_features, embed_dim)

        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                batch_first=True
            )
            for _ in range(num_layers)
        ])

        # head[i] predicts feature at position i+1, sized to that vocab
        self.output_heads = nn.ModuleList([
            nn.Linear(embed_dim, VOCAB_SIZES[i + 1])
            for i in range(4)
        ])

    def forward(self, x):
        """x : LongTensor (5,) — [skill, exp, company, edu, loc]"""
        positions = torch.arange(num_features, device=x.device)

        vectors = torch.stack([
            self.embeddings[i](x[i]) for i in range(num_features)
        ]).unsqueeze(0)                              # (1, 5, 32)

        vectors = vectors + self.position_emb(positions)
        out     = self.blocks(vectors)               # (1, 5, 32)

        return [self.output_heads[i](out[0, i]) for i in range(4)]

    def encode(self, x):
        """Return a single dense vector representing the full resume."""
        positions = torch.arange(num_features, device=x.device)

        vectors = torch.stack([
            self.embeddings[i](x[i]) for i in range(num_features)
        ]).unsqueeze(0)

        vectors = vectors + self.position_emb(positions)
        out     = self.blocks(vectors)
        return out.mean(dim=1)                       # (1, 32)