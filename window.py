import torch
from torch.utils.data import Dataset, DataLoader

# --- Step 2: Sliding Window Dataset ---

context_length = 32  # how many characters the model sees at once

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

# create dataset and dataloader
dataset = CharDataset(data, context_length)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

print(f"Total training samples: {len(dataset)}")
print(f"Sample input:  {dataset[0][0]}")
print(f"Sample target: {dataset[0][1]}")