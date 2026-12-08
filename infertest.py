import torch
import torch.nn as nn
import numpy as np
import json

class SignModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 256, num_layers=2,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(256, n_classes)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

label_to_idx = json.load(open("labels.json"))
idx_to_label = {v: k for k, v in label_to_idx.items()}
model = SignModel(n_classes=len(label_to_idx))
model.load_state_dict(torch.load("model.pth"))
model.eval()

for i in range(10):
    x = np.load(f"landmarks/{i:05d}.npy")
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(dim=1).item()
    print(f"[{i:05d}] → {idx_to_label[pred]}")   
