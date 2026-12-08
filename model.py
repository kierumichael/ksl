import torch
import torch.nn as nn
import numpy as np
import json, os

# Load data
manifest = json.load(open("manifest.json"))
data, labels = [], []
label_to_idx = {}

for entry in manifest:
    path = f"landmarks/{entry['id']:05d}.npy"
    if not os.path.exists(path):
        continue
    word = entry["word"]
    if word not in label_to_idx:
        label_to_idx[word] = len(label_to_idx)
    data.append(np.load(path))
    labels.append(label_to_idx[word])

X = torch.tensor(np.array(data), dtype=torch.float32)
y = torch.tensor(labels, dtype=torch.long)
print(f"X: {X.shape}, y: {y.shape}, classes: {len(label_to_idx)}")

# Model
class SignModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 256, num_layers=2,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(256, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = SignModel(n_classes=len(label_to_idx))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# Train
for epoch in range(100):
    model.train()
    loss = loss_fn(model(X), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss={loss.item():.4f}")

# Test (self-classification)
model.eval()
with torch.no_grad():
    preds = model(X).argmax(dim=1)
    correct = (preds == y).sum().item()
    print(f"\nAccuracy: {correct}/{len(y)} ({100*correct/len(y):.0f}%)")

# Save
torch.save(model.state_dict(), "model.pth")
idx_to_label = {v: k for k, v in label_to_idx.items()}
json.dump(label_to_idx, open("labels.json", "w"), indent=2)
print("Saved model.pth + labels.json")   
