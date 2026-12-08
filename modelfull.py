import torch
import torch.nn as nn
import numpy as np
import json, os
from torch.utils.data import DataLoader, TensorDataset, random_split

# --- Load data ---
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
print(f"X: {X.shape}, classes: {len(label_to_idx)}")

# --- Split ---
dataset = TensorDataset(X, y)
train_ds, val_ds = random_split(
    dataset, [int(0.9 * len(dataset)),
              int(0.1 * len(dataset))])
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=256)

# --- Model ---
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

# --- Train ---
best_val = float("inf")
patience = 5
wait = 0

for epoch in range(200):
    model.train()
    train_loss = 0
    for xb, yb in train_dl:
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(train_ds)

    # Val
    model.eval()
    val_loss, correct = 0, 0
    with torch.no_grad():
        for xb, yb in val_dl:
            pred = model(xb)
            val_loss += loss_fn(pred, yb).item() * xb.size(0)
            correct += (pred.argmax(1) == yb).sum().item()
    val_loss /= len(val_ds)
    val_acc = 100 * correct / len(val_ds)

    print(f"Epoch {epoch}: "
          f"train={train_loss:.4f} "
          f"val={val_loss:.4f} "
          f"acc={val_acc:.1f}%")

    # Early stopping
    if val_loss < best_val:
        best_val = val_loss
        wait = 0
        torch.save(model.state_dict(), "model.pth")
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stop at epoch {epoch}")
            break

# --- Load best, final test ---
model.load_state_dict(torch.save(
    model.state_dict(), "model.pth"))
model.eval()
with torch.no_grad():
    preds = model(X).argmax(dim=1)
    correct = (preds == y).sum().item()
    print(f"\nFull accuracy: "
          f"{correct}/{len(y)} ({100*correct/len(y):.1f}%)")

# --- Save labels ---
json.dump(label_to_idx, open("labels.json", "w"), indent=2)
print("Saved model.pth + labels.json")   
