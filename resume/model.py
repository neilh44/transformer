import torch
import torch.nn as nn

# vocab sizes
skill_size      = 6
experience_size = 10
companies_size  = 10
education_size  = 4
location_size   = 5

embed_dim      = 32
num_heads      = 2
num_layers     = 2
num_features   = 5  # our sliding window is all 5 features

class ResumeTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # separate embedding per feature
        self.skill_emb      = nn.Embedding(skill_size,      embed_dim)
        self.experience_emb = nn.Embedding(experience_size, embed_dim)
        self.companies_emb  = nn.Embedding(companies_size,  embed_dim)
        self.education_emb  = nn.Embedding(education_size,  embed_dim)
        self.location_emb   = nn.Embedding(location_size,   embed_dim)

        # position embedding
        self.position_emb   = nn.Embedding(num_features, embed_dim)

        # transformer
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                batch_first=True
            ) for _ in range(num_layers)
        ])

        # CEO layer → predicts next feature token
        self.output_head = nn.Linear(embed_dim, max(skill_size, experience_size, companies_size, education_size, location_size))

    def forward(self, x):
        positions = torch.arange(num_features)

        vectors = torch.stack([
            self.skill_emb(x[0]),
            self.experience_emb(x[1]),
            self.companies_emb(x[2]),
            self.education_emb(x[3]),
            self.location_emb(x[4]),
        ]).unsqueeze(0)

        vectors = vectors + self.position_emb(positions)
        out = self.blocks(vectors)
        return self.output_head(out)


    def encode(self, x):
        positions = torch.arange(num_features)

        vectors = torch.stack([
            self.skill_emb(x[0]),
            self.experience_emb(x[1]),
            self.companies_emb(x[2]),
            self.education_emb(x[3]),
            self.location_emb(x[4]),
        ]).unsqueeze(0)

        vectors = vectors + self.position_emb(positions)
        out = self.blocks(vectors)

        # return mean of all feature vectors as single resume vector
        return out.mean(dim=1)

model = ResumeTransformer()
print("Model created!")
print("Parameters:", sum(p.numel() for p in model.parameters()))