import torch
import torch.nn.functional as F
from model import ResumeTransformer

skill_vocab      = {"python":0, "java":1, "aws":2, "bedrock":3, "ai":4, "ml":5}
location_vocab   = {"ahmedabad":0, "delhi":1, "pune":2, "bangalore":3, "mumbai":4}
education_vocab  = {"btech":0, "msc":1, "bcom":2, "mba":3}
experience_vocab = {i: i-1 for i in range(1, 11)}
companies_vocab  = {i: i-1 for i in range(1, 11)}

import sqlite3

def fetch_resumes_from_db():
    conn = sqlite3.connect("resumes.db")
    cursor = conn.cursor()
    cursor.execute("SELECT skill, experience, num_companies, education, location FROM resumes")
    rows = cursor.fetchall()
    conn.close()
    return [
        {"skill": r[0], "experience": r[1], "num_companies": r[2],
         "education": r[3], "location": r[4]}
        for r in rows
    ]

resumes = fetch_resumes_from_db()
print(f"Loaded {len(resumes)} resumes from DB")

def tokenize(r):
    return torch.tensor([
        skill_vocab[r["skill"]],
        experience_vocab[r["experience"]],
        companies_vocab[r["num_companies"]],
        education_vocab[r["education"]],
        location_vocab[r["location"]],
    ])

model = ResumeTransformer()
model.load_state_dict(torch.load("resume_model.pth"))
model.eval()

# encode all resumes
resume_vectors = [model.encode(tokenize(r)) for r in resumes]

# query
query = {
    "skill": "python", "experience": 4,
    "num_companies": 3, "education": "msc", "location": "mumbai"
}

query_vector = model.encode(tokenize(query))

# compare query with all resumes
scores = [F.cosine_similarity(query_vector, rv).item() for rv in resume_vectors]

# rank resumes
ranked = sorted(zip(scores, resumes), reverse=True)

print("Resume Search. Type 'quit' to exit.\n")

while True:
    print("Available skills    :", list(skill_vocab.keys()))
    print("Available locations :", list(location_vocab.keys()))
    print("Available education :", list(education_vocab.keys()))

    skill      = input("Skill: ")
    experience = int(input("Experience (1-10): "))
    companies  = int(input("Num companies (1-10): "))
    education  = input("Education: ")
    location   = input("Location: ")

    if skill == "quit":
        break

    query = {
        "skill": skill, "experience": experience,
        "num_companies": companies, "education": education,
        "location": location
    }

    query_vector = model.encode(tokenize(query))
    scores       = [F.cosine_similarity(query_vector, rv).item() for rv in resume_vectors]
    ranked       = sorted(zip(scores, resumes), reverse=True)

    print("\nBest matches:\n")
    for score, resume in ranked:
        print(f"{score:.4f} → {resume}")
    print()
