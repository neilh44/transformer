import torch
import json
import os
from encode import encode_text

# ── 1. Resume Folder ───────────────────────────────────────
RESUMES_FOLDER = "resumes"  # folder containing all .txt resume files

# ── 2. Build vector store from folder ─────────────────────
def build_vector_store(folder):
    store = []
    for filename in os.listdir(folder):
        if not filename.endswith(".txt"):
            continue
        name = os.path.splitext(filename)[0]  # "resume_nilesh.txt" → "resume_nilesh"
        filepath = os.path.join(folder, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        vec = encode_text(text)
        store.append({"name": name, "vector": vec})
        print(f"Encoded: {name}")
    return store

# ── 3. Cosine similarity search ────────────────────────────
def search(query_text, store, top_k=3):
    query_vec = encode_text(query_text)
    results = []
    for entry in store:
        score = torch.nn.functional.cosine_similarity(
            query_vec.unsqueeze(0),
            entry["vector"].unsqueeze(0)
        ).item()
        results.append({"name": entry["name"], "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]

# ── 4. Run ─────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Building vector store from '{RESUMES_FOLDER}' folder...")
    store = build_vector_store(RESUMES_FOLDER)

    print("\nEnter a job description or skill query.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query: ").strip()
        if query.lower() == "exit":
            break

        results = search(query, store)
        print("\nTop Matches:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['name']}  —  Score: {r['score']:.4f}")
        print()