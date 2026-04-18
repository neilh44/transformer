import torch
import torch.nn.functional as F
import json
import os
from model import ResumeEncoder, num_locations, num_skills, num_educations, num_experiences, num_companies
from tokenizer import encode

# ── 1. Load labels ─────────────────────────────────────────
with open("labels.json", "r") as f:
    labels = json.load(f)

locations   = labels["locations"]
skills_list = labels["skills"]
educations  = labels["educations"]
experiences = labels["experiences"]
companies   = labels["companies"]

context_length = 64

# ── 2. Load model ──────────────────────────────────────────
encoder = ResumeEncoder()
encoder.load_state_dict(torch.load("resume_encoder.pth", map_location="cpu"))
encoder.eval()

# ── 3. Get label IDs from text ─────────────────────────────
def get_label_ids(text):
    ids = encode(text)
    ids = ids[:context_length]
    ids += [0] * (context_length - len(ids))
    x = torch.tensor([ids])

    with torch.no_grad():
        loc_logits, skill_logits, edu_logits, exp_logits, comp_logits = encoder(x)

    return (
        loc_logits.argmax(dim=-1).item(),
        skill_logits.argmax(dim=-1).item(),
        edu_logits.argmax(dim=-1).item(),
        exp_logits.argmax(dim=-1).item(),
        comp_logits.argmax(dim=-1).item()
    )

# ── 4. Build one-hot vector ────────────────────────────────
def to_vector(loc_id, skill_id, edu_id, exp_id, comp_id):
    return torch.cat([
        F.one_hot(torch.tensor(loc_id),   num_classes=num_locations).float(),
        F.one_hot(torch.tensor(skill_id), num_classes=num_skills).float(),
        F.one_hot(torch.tensor(edu_id),   num_classes=num_educations).float(),
        F.one_hot(torch.tensor(exp_id),   num_classes=num_experiences).float(),
        F.one_hot(torch.tensor(comp_id),  num_classes=num_companies).float(),
    ])  # (3+30+3+2+3 = 41,)

# ── 5. Build vector store ──────────────────────────────────
def build_store(folder="resumes"):
    store = []
    for filename in os.listdir(folder):
        if not filename.endswith(".txt"):
            continue
        name = os.path.splitext(filename)[0]
        with open(os.path.join(folder, filename), "r", encoding="utf-8") as f:
            text = f.read()

        loc_id, skill_id, edu_id, exp_id, comp_id = get_label_ids(text)
        vec = to_vector(loc_id, skill_id, edu_id, exp_id, comp_id)

        store.append({
            "name":      name,
            "vector":    vec,
            "location":  locations[loc_id],
            "skill":     skills_list[skill_id],
            "education": educations[edu_id],
            "experience": experiences[exp_id],
            "company":   companies[comp_id]
        })
        print(f"Encoded: {name}  →  {locations[loc_id]} | {skills_list[skill_id]} | {experiences[exp_id]} | {companies[comp_id]}")
    return store

# ── 6. Search ──────────────────────────────────────────────
def search(query, store, top_k=3):
    loc_id, skill_id, edu_id, exp_id, comp_id = get_label_ids(query)
    query_vec = to_vector(loc_id, skill_id, edu_id, exp_id, comp_id)

    results = []
    for entry in store:
        score = F.cosine_similarity(
            query_vec.unsqueeze(0),
            entry["vector"].unsqueeze(0),
            dim=1
        ).item()
        results.append({
            "name":       entry["name"],
            "score":      score,
            "location":   entry["location"],
            "skill":      entry["skill"],
            "education":  entry["education"],
            "experience": entry["experience"],
            "company":    entry["company"]
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# ── 7. Run ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("Building vector store...")
    store = build_store("resumes")

    print("\nEnter a job description or skill query.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() == "exit":
            break

        results = search(query, store)
        print("\nTop Matches:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['name']}")
            print(f"     Location  : {r['location']}")
            print(f"     Skill     : {r['skill']}")
            print(f"     Education : {r['education']}")
            print(f"     Experience: {r['experience']}")
            print(f"     Company   : {r['company']}")
            print(f"     Score     : {r['score']:.4f}")
        print()