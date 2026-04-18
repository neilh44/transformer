import torch
from torch.utils.data import Dataset, DataLoader

# --- Block 1: Tokenizer ---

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

data = encode(text)

print(f"Vocab size: {vocab_size}")
print(f"Encoded length: {len(data)}")

# --- Block 2: Sliding Window Dataset ---

context_length = 32

class CharDataset(Dataset):
    def __init__(self, data, context_length):
        self.data = data
        self.context_length = context_length

    def __len__(self):
        return len(self.data) - self.context_length

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.context_length]
        y = self.data[idx + 1 : idx + self.context_length + 1]
        return torch.tensor(x), torch.tensor(y)

dataset = CharDataset(data, context_length)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

print(f"Total training samples: {len(dataset)}")
print(f"Sample input:  {dataset[0][0]}")
print(f"Sample target: {dataset[0][1]}")


import torch.nn as nn
import torch.nn.functional as F

# --- Block 3: Transformer Model ---

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, context_length):
        super().__init__()

        # Embedding: token number → vector
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)

        # Positional Embedding: position → vector
        self.position_embedding = nn.Embedding(context_length, embed_dim)

        # Transformer Blocks (Attention + FFN stacked)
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

        # Output Head: vector → scores for each character
        self.output_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape

        # token + positional embeddings
        tok_emb = self.token_embedding(x)
        pos_emb = self.position_embedding(torch.arange(T, device=x.device))
        x = tok_emb + pos_emb

        # pass through transformer blocks
        x = self.blocks(x)

        # predict next token scores
        logits = self.output_head(x)
        return logits


# model hyperparameters
embed_dim       = 64
num_heads       = 2
num_layers      = 2
context_length  = 32

model = TransformerModel(vocab_size, embed_dim, num_heads, num_layers, context_length)

print(f"Model created successfully!")
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")


# --- Block 4: Training Loop ---

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

epochs = 1000

for epoch in range(epochs):
    for x, y in dataloader:

        # forward pass
        logits = model(x)

        # calculate loss
        # logits shape: (batch, time, vocab_size)
        # y shape: (batch, time)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        y = y.view(B * T)

        loss = F.cross_entropy(logits, y)

        # backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # print loss every 100 epochs
    if (epoch + 1) % 100 == 0:
        print(f"Epoch {epoch + 1} / {epochs}  |  Loss: {loss.item():.4f}")

        torch.save(model.state_dict(), "model.pth")
        print("Model saved!")


# --- Block 5: Text Generation ---

def generate(model, start_text, max_new_chars=100):
    model.eval()
    input_ids = encode(start_text)
    input_tensor = torch.tensor([input_ids])

    generated = input_ids.copy()

    with torch.no_grad():
        for _ in range(max_new_chars):
            x = torch.tensor([generated[-context_length:]])
            logits = model(x)
            next_token_logits = logits[0, -1, :]
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.argmax(probs).item()
            generated.append(next_token)

    return decode(generated)

print(generate(model, start_text="The agent"))