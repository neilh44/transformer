import json
with open("vocab.json", "r") as f:
    vocab = json.load(f)
print(f"vocab size: {len(vocab['stoi'])}")
print(f"sample keys: {list(vocab['stoi'].keys())[:20]}")