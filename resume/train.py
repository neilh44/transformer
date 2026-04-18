import torch
import torch.nn as nn
import torch.nn.functional as F
from model import ResumeTransformer

# tokenized resumes
skill_size      = 30   # matches encoder
experience_size = 2
companies_size  = 3
education_size  = 3
location_size   = 3

resumes = [built from labelled_resumes.json]

model     = ResumeTransformer()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 1000

for epoch in range(1, epochs + 1):
    total_loss = 0

    for resume in resumes:
        x = torch.tensor(resume)

        # input  → first 4 features
        # target → last 4 features (predict next feature)
        logits = model(x)  # shape [1, 5, 10]

        # predict each next feature
        loss = 0
        for i in range(4):
            loss += F.cross_entropy(logits[0, i], x[i+1])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch % 100 == 0:
        print(f"Epoch {epoch} / {epochs}  |  Loss: {total_loss/len(resumes):.4f}")

torch.save(model.state_dict(), "resume_model.pth")
print("Model saved!")