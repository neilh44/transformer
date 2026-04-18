import torch
import torch.nn as nn

# vocab sizes
skill_size      = 6
experience_size = 10
companies_size  = 10
education_size  = 4
location_size   = 5

embed_dim = 8  # small for now, we will increase later

# separate embedding table per feature
skill_emb      = nn.Embedding(skill_size,      embed_dim)
experience_emb = nn.Embedding(experience_size, embed_dim)
companies_emb  = nn.Embedding(companies_size,  embed_dim)
education_emb  = nn.Embedding(education_size,  embed_dim)
location_emb   = nn.Embedding(location_size,   embed_dim)

# tokenized resume 1 → [0, 4, 1, 0, 0]
resume = torch.tensor([0, 4, 1, 0, 0])

# embed each feature separately
vectors = torch.stack([
    skill_emb(resume[0]),
    experience_emb(resume[1]),
    companies_emb(resume[2]),
    education_emb(resume[3]),
    location_emb(resume[4]),
])

print("Shape:", vectors.shape)
print(vectors)