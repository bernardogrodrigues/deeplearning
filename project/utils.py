import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

def test_score_fn(model, test_loader):
    model.eval()

    device = next(model.parameters()).device
    model.to(device)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            predicted_labels = torch.argmax(predictions, dim=1)

            correct += (predicted_labels == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    
    return accuracy

# Plot the training loss and validation score
def plot_history(history):
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    ax1.plot(history['train_loss'], 'b-', label='Train loss')
    ax2.plot(history['val_score'], 'r-', label='Val score')

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training loss')
    ax2.set_ylabel('Validation score')
    ax2.set_ylim(0, 1)
    fig.legend(loc='center right', bbox_to_anchor=(0.9, 0.5))
    plt.show()


def plot_learning_curves(histories):
    import matplotlib.pyplot as plt
    import torch

    max_epochs = max(len(h["train_loss"]) for h in histories)

    train_mean = []
    train_std = []
    val_mean = []
    val_std = []

    for epoch in range(max_epochs):
        train_values = [
            h["train_loss"][epoch]
            for h in histories
            if epoch < len(h["train_loss"])
        ]

        val_values = [
            h["val_score"][epoch]
            for h in histories
            if epoch < len(h["val_score"])
        ]

        train_values = torch.tensor(train_values)
        val_values = torch.tensor(val_values)

        train_mean.append(train_values.mean().item())
        val_mean.append(val_values.mean().item())

        train_std.append(
            train_values.std().item() if len(train_values) > 1 else 0.0
        )
        val_std.append(
            val_values.std().item() if len(val_values) > 1 else 0.0
        )

    epochs = range(1, max_epochs + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    ax1.plot(epochs, train_mean, 'b-', label='Mean train loss')
    ax1.fill_between(
        epochs,
        [m - s for m, s in zip(train_mean, train_std)],
        [m + s for m, s in zip(train_mean, train_std)],
        alpha=0.2
    )

    ax2.plot(epochs, val_mean, 'r-', label='Mean validation accuracy')
    ax2.fill_between(
        epochs,
        [m - s for m, s in zip(val_mean, val_std)],
        [m + s for m, s in zip(val_mean, val_std)],
        alpha=0.2
    )

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training loss')
    ax2.set_ylabel('Validation accuracy')
    ax2.set_ylim(0, 1)

    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')

    plt.title('Learning curves (mean ± std over 3 seeds)')
    plt.tight_layout()
    plt.show()
