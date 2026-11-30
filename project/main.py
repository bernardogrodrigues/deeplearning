import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats, image_loaders
from train import train, get_device, set_seed
from models import MLP
from utils import test_score_fn, plot_history

data = load_coco_dominant10()

# Structure of each split
for split in data:
    print(f"\n{split.upper()}")

    print(f"Images shape: {data[split]['images'].shape}")
    print(f"Labels shape: {data[split]['labels'].shape}")

    label_counts = torch.bincount(data[split]["labels"])

    print("Class distribution:")
    for class_idx, class_name in enumerate(CLASSES):
        print(f"    {class_name}: {label_counts[class_idx].item()}")

    if split == "train":
        mean, std = channel_stats(data[split]["images"])
        print(f"\nNormalization statistics (training set):")
        print(f"Channel mean: {mean}")
        print(f"Channel std: {std}")

# print (data["train"]["images"])

# Normalization
train_loader, val_loader, test_loader = image_loaders(data, batch_size=64, mean=mean, std=std)
# ---------------------------------------------- 2.1 ----------------------------------------------
# # Train the model
# set_seed(0)
# mlp_0d = MLP(dim_layers=[64*64*3, 10]) #where 0d stands for 0 hidden layers

# optimizer = torch.optim.SGD(mlp_0d.parameters(), lr=0.01)

# Check what device is being used (CPU or GPU)
print(get_device())

# criterion = nn.NLLLoss()

def loss_fn (model, batch): # batch is a tuple of (images, labels)
    predictions = model(batch[0])
    loss = criterion(predictions, batch[1])
    return loss

def val_score_fn(model):
    correct = 0
    total = 0

    for images, labels in val_loader:
        predictions = model(images)
        predicted_labels = torch.argmax(predictions, dim=1)
        correct += (predicted_labels == labels).sum().item()
        total += labels.size(0)
    
    accuracy = correct / total

    return accuracy

# # Train the model
# history = train(mlp_0d, optimizer, loss_fn, train_loader, val_score_fn, epochs=20)

# # Plot the training loss and validation score
# plot_history(history)

# # Test accuracy of the best epoch model
# test_accuracy = test_score_fn(mlp_0d, test_loader)
# print (f"Test accuracy: {test_accuracy:.4f}")


# ---------------------------------------------- 2.2 ----------------------------------------------

epochs = 20
seeds = [0, 1, 2]
results = []

optimizers = ["SGD", "Adam", "AdamW"]
schedulers = ["None", "StepLR", "LinearLR", "Cosine", "WarmRestarts"]

for opt in optimizers:

    for sched in schedulers:

        val_scores = []

        for seed in seeds:

            set_seed(seed)

            model = MLP(
                dim_layers=[12288, 256, 10],
                activation_fn=F.relu,
                dropout_prob=0.0
            )

            if opt == "SGD":
                optimizer = torch.optim.SGD(
                    model.parameters(), lr=0.01
                )

            elif opt == "Adam":
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=0.001
                )

            elif opt == "AdamW":
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=0.001
                )

            if sched == "None":
                scheduler = None

            elif sched == "StepLR":
                scheduler = torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=5, gamma=0.1
                )

            elif sched == "LinearLR":
                scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1.0,
                    end_factor=0.1, total_iters=epochs
                )

            elif sched == "Cosine":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=epochs
                )

            elif sched == "WarmRestarts":
                scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    optimizer, T_0=epochs
                )

            criterion = nn.NLLLoss()

            history = train(
                model,
                optimizer,
                loss_fn,
                train_loader,
                val_score_fn,
                epochs=epochs,
                scheduler=scheduler,
                patience=3
            )

            best_val_accuracy = max(history["val_score"])
            val_scores.append(best_val_accuracy)

        scores = torch.tensor(val_scores)

        results.append({
            "optimizer": opt,
            "scheduler": sched,
            "mean": scores.mean().item(),
            "std": scores.std().item()
        })

        print(
            f"{opt:6s} | {sched:12s} | "
            f"{scores.mean():.4f} ± {scores.std():.4f}"
        )

# Plot the training loss and validation score
#plot_history(history)

# Test accuracy of the best epoch model
# test_scores = []

# for seed in seeds:

#     set_seed(seed)

#     # Initialize the selected model
#     # Initialize the selected optimizer
#     # Initialize the selected scheduler

#     history = train(
#         model,
#         optimizer,
#         loss_fn,
#         train_loader,
#         val_score_fn,
#         epochs=epochs,
#         scheduler=scheduler,
#         patience=3
#     )

#     test_accuracy = test_score_fn(model, test_loader)
#     test_scores.append(test_accuracy)

# test_scores = torch.tensor(test_scores)

# print(f"Test accuracy: {test_scores.mean():.4f} ± {test_scores.std():.4f}")