import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Vocabulary (must match training) ---
text = """A recruitment agency receives hundreds of applications
every day. The job posting agent publishes open roles on
various platforms. The resume screening agent filters
candidates based on skills and experience."""

chars = sorted(list(set(text)))
vocab_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# --- Model (must match training) ---
embed_dim      = 64
num_heads      = 2
num_layers     = 2
context_length = 32

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, context_length):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(context_length, embed_dim)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.1,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        self.output_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        tok_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(torch.arange(T, device=x.device))
        x = self.blocks(tok_emb + pos_emb)
        return self.output_head(x)

# --- Load saved model ---
model = TransformerModel(vocab_size, embed_dim, num_heads, num_layers, context_length)
model.load_state_dict(torch.load("model.pth"))
model.eval()

# --- Generate ---
def generate(start_text, max_new_chars=100, temperature=0.8):
    ids = encode(start_text)
    with torch.no_grad():
        for _ in range(max_new_chars):
            x      = torch.tensor([ids[-context_length:]])
            logits = model(x)[0, -1, :]
            probs  = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            ids.append(next_id)
    return decode(ids)

# --- Interactive Loop ---
print("Model loaded. Type your starting text and press Enter.")
print("Type 'quit' to exit.\n")

while True:
    query = input("Your text: ")
    if query.lower() == 'quit':
        break
    print(generate(query))
    print()