import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from metrics import accuracy

def predict_all(model, test_loader, transform=None):
    model.eval()
    device = next(model.parameters()).device
    preds, ys = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            if transform is not None:
                x = transform(x)
            preds.append(model(x).argmax(dim=1).cpu())
            ys.append(y)
    return torch.cat(preds), torch.cat(ys)

def test_score_fn(model, test_loader, transform=None):
    predicts, labels = predict_all(model, test_loader, transform=transform)
    return accuracy(predicts, labels)

# Plot the training loss and validation score
def plot_history(histories, bleu=False):
    """histories: um dict (uma run) ou uma lista de dicts (várias seeds -> média ± std)."""
    if isinstance(histories, dict):
        histories = [histories]
    n = max(len(h["train_loss"]) for h in histories)  # com early stopping as runs têm tamanhos diferentes
    epochs = range(1, n + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    for ax, key, color, label in [(ax1, "train_loss", "b", "Train loss"),
                                  (ax2, "val_score", "r", "Val score")]:
        mean, std = [], []
        for e in range(n):
            v = torch.tensor([h[key][e] for h in histories if e < len(h[key])])
            mean.append(v.mean())
            std.append(v.std() if len(v) > 1 else torch.tensor(0.0))
        mean, std = torch.stack(mean), torch.stack(std)

        ax.plot(epochs, mean, color + "-", label=label)
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax2.set_ylabel("Validation score")
    if not bleu:
        ax2.set_ylim(0, 50)
    fig.legend(loc="center right", bbox_to_anchor=(0.9, 0.5))
    if len(histories) > 1:
        plt.title(f"Mean ± std over {len(histories)} seeds")
    plt.show()

def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)