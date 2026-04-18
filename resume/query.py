import torch
import torch.nn.functional as F
from model import ResumeTransformer

skill_vocab      = {"python":0, "java":1, "aws":2, "bedrock":3, "ai":4, "ml":5}
location_vocab   = {"ahmedabad":0, "delhi":1, "pune":2, "bangalore":3, "mumbai":4}
education_vocab  = {"btech":0, "msc":1, "bcom":2, "mba":3}
experience_vocab = {i: i-1 for i in range(1, 11)}
companies_vocab  = {i: i-1 for i in range(1, 11)}

itos_skill      = {v:k for k,v in skill_vocab.items()}
itos_location   = {v:k for k,v in location_vocab.items()}
itos_education  = {v:k for k,v in education_vocab.items()}
itos_experience = {v:k for k,v in experience_vocab.items()}
itos_companies  = {v:k for k,v in companies_vocab.items()}

model = ResumeTransformer()
model.load_state_dict(torch.load("resume_model.pth"))
model.eval()

# your query
query = [
    skill_vocab["python"],
    experience_vocab[4],
    companies_vocab[3],
    education_vocab["msc"],
    location_vocab["mumbai"],
]

x = torch.tensor(query)

decoders = [itos_experience, itos_companies, itos_education, itos_location]
names    = ["experience", "num_companies", "education", "location"]

with torch.no_grad():
    logits = model(x)
    for i in range(4):
        probs     = F.softmax(logits[0, i], dim=-1)
        predicted = torch.argmax(probs).item()
        print(f"{names[i]} → {decoders[i][predicted]}")
