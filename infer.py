import torch
import torch.nn as nn
import numpy as np
import json, os, sys

class SignModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(126, 256, num_layers=2,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(256, n_classes)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# --- Load model ---
label_to_idx = json.load(open("labels.json"))
idx_to_label = {v: k for k, v in label_to_idx.items()}
model = SignModel(n_classes=len(label_to_idx))
model.load_state_dict(torch.load("model.pth"))
model.eval()

# --- Load manifest ---
manifest = json.load(open("manifest.json"))

# --- Predict from pre-extracted landmarks ---
def predict_all():
    results = []
    correct = 0
    total = len(manifest)
    for i, entry in enumerate(manifest):
        path = f"landmarks/{entry['id']:05d}.npy"
        if not os.path.exists(path):
            continue
        x = np.load(path)
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()
        pred_word = idx_to_label[pred]
        is_correct = (pred_word == entry["word"])
        if is_correct:
            correct += 1

        results.append({
            "id": entry["id"],
            "true": entry["word"],
            "pred": pred_word
        })

        # Progress feedback
        mark = "✓" if is_correct else "✗"
        print(f"[{i+1}/{total}] {mark} "
              f"{entry['word']} → {pred_word}")

        # Running accuracy every 100
        if (i + 1) % 100 == 0:
            print(f"  --- "
                  f"running accuracy: "
                  f"{100*correct/(i+1):.1f}% ---")

    return results, correct

# --- Run ---
if len(sys.argv) > 1 and sys.argv[1] == "--single":
    i = int(sys.argv[2])
    x = np.load(f"landmarks/{i:05d}.npy")
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        pred = model(x).argmax(dim=1).item()
    print(f"[{i:05d}] → {idx_to_label[pred]}")

else:
    print(f"Predicting {len(manifest)} signs...\n")
    results, correct = predict_all()
    total = len(results)
    print(f"\n{'='*40}")
    print(f"Final accuracy: {correct}/{total} "
          f"({100*correct/total:.1f}%)")
    print(f"{'='*40}")

    # Show errors
    errors = [r for r in results if r["true"] != r["pred"]]
    if errors:
        print(f"\n--- {len(errors)} errors ---")
        for r in errors:
            print(f"  [{r['id']:05d}] "
                  f"true={r['true']}  pred={r['pred']}")

    json.dump(results, open("predictions.json", "w"),
              indent=2)
    print(f"\nSaved predictions.json")   
