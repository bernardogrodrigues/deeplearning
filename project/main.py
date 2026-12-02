import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats, image_loaders
from train import train, get_device, set_seed
from models import MLP
from utils import test_score_fn, plot_history, plot_learning_curves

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
# EXPERIMENT WITH DIFFERENT OPTIMIZERS AND SCHEDULERS
# epochs = 20
seeds = [0, 1, 2]
# results = []

# optimizers = ["SGD", "Adam", "AdamW"]
# schedulers = ["None", "StepLR", "LinearLR", "Cosine", "WarmRestarts"]

criterion = nn.NLLLoss()

# for opt in optimizers:

#     for sched in schedulers:

#         val_scores = []

#         for seed in seeds:

#             set_seed(seed)

#             model = MLP(
#                 dim_layers=[64*64*3, 64*3, 10],
#                 activation_fn=F.relu,
#                 dropout_prob=0.0)

#             if opt == "SGD":
#                 optimizer = torch.optim.SGD(
#                     model.parameters(), lr=0.01)

#             elif opt == "Adam":
#                 optimizer = torch.optim.Adam(
#                     model.parameters(), lr=0.01)

#             elif opt == "AdamW":
#                 optimizer = torch.optim.AdamW(
#                     model.parameters(), lr=0.01)

#             if sched == "None":
#                 scheduler = None

#             elif sched == "StepLR":
#                 scheduler = torch.optim.lr_scheduler.StepLR(
#                     optimizer, step_size=5, gamma=0.1)

#             elif sched == "LinearLR":
#                 scheduler = torch.optim.lr_scheduler.LinearLR(
#                     optimizer, start_factor=1.0,
#                     end_factor=0.1, total_iters=epochs)

#             elif sched == "Cosine":
#                 scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#                     optimizer, T_max=epochs)

#             elif sched == "WarmRestarts":
#                 scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
#                     optimizer, T_0=epochs)

#             history = train(
#                 model,
#                 optimizer,
#                 loss_fn,
#                 train_loader,
#                 val_score_fn,
#                 epochs=epochs,
#                 scheduler=scheduler,
#                 patience=3)

#             best_val_accuracy = max(history["val_score"])
#             val_scores.append(best_val_accuracy)

#         scores = torch.tensor(val_scores)

#         results.append({
#             "optimizer": opt,
#             "scheduler": sched,
#             "mean": scores.mean().item(),
#             "std": scores.std().item()})

#         print(
#             f"{opt:6s} | {sched:12s} | "
#             f"{scores.mean():.4f} ± {scores.std():.4f}")
        
# # Select the best configuration using mean validation accuracy
# best_result = max(results, key=lambda x: x["mean"])

# best_opt = best_result["optimizer"]
# best_sched = best_result["scheduler"]

# print(f"\nBest configuration:")
# print(f"Optimizer: {best_opt}")
# print(f"Scheduler: {best_sched}")
# print(f"Validation accuracy: {best_result['mean']:.4f} ± {best_result['std']:.4f}")

# EXPERIMENT WITH DIFFERENT MAX EPOCHS AND EARLY-STOPPING PATIENCE

# epochs_options = [10, 20, 40]
# patience_options = [3, 5, 7, 9]

# training_results = []

# for max_epochs in epochs_options:

#     for patience in patience_options:

#         val_scores = []
#         training_lengths = []

#         for seed in seeds:

#             set_seed(seed)

#             model = MLP(
#                 dim_layers=[64*64*3, 64*3, 10],
#                 activation_fn=F.relu,
#                 dropout_prob=0.0)

#             optimizer = torch.optim.SGD(
#                 model.parameters(), lr=0.01)

#             scheduler = torch.optim.lr_scheduler.LinearLR(
#                 optimizer, start_factor=1.0,
#                     end_factor=0.1, total_iters=epochs)

#             history = train(
#                 model,
#                 optimizer,
#                 loss_fn,
#                 train_loader,
#                 val_score_fn,
#                 epochs=max_epochs,
#                 scheduler=scheduler,
#                 patience=patience)

#             val_scores.append(max(history["val_score"]))
#             training_lengths.append(len(history["val_score"]))

#         scores = torch.tensor(val_scores)

#         training_results.append({
#             "epochs": max_epochs,
#             "patience": patience,
#             "mean": scores.mean().item(),
#             "std": scores.std().item(),
#             "training_length": sum(training_lengths) / len(training_lengths)
#         })

#         print(
#             f"Epochs: {max_epochs:2d} | "
#             f"Patience: {patience} | "
#             f"Validation accuracy: "
#             f"{scores.mean():.4f} ± {scores.std():.4f} | "
#             f"Average epochs trained: "
#             f"{sum(training_lengths) / len(training_lengths):.1f}")

# # Select the best combination using validation accuracy
# best_training_result = max(
#     training_results,
#     key=lambda x: x["mean"])

# best_epochs = best_training_result["epochs"]
# best_patience = best_training_result["patience"]

# print("\nSelected training configuration:")
# print(f"Maximum epochs: {best_epochs}")
# print(f"Early-stopping patience: {best_patience}")
# print(
#     f"Validation accuracy: "
#     f"{best_training_result['mean']:.4f} "
#     f"± {best_training_result['std']:.4f}")


# # EVALUATE THE FINAL MODEL ON THE TEST SET
# test_scores = []
# histories = []

# for seed in seeds:

#     set_seed(seed)

#     model = MLP(
#         dim_layers=[64*64*3, 64*3, 10],
#         activation_fn=F.relu,
#         dropout_prob=0.0)

#     best_optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
#     best_scheduler = torch.optim.lr_scheduler.LinearLR(best_optimizer, start_factor=1.0, end_factor=0.1, total_iters=20)
#     best_epochs = 20
#     best_patience = 5

#     history = train(
#         model,
#         best_optimizer,
#         loss_fn,
#         train_loader,
#         val_score_fn,
#         epochs=best_epochs,
#         scheduler=best_scheduler,
#         patience=best_patience)

#     histories.append(history)

#     # train() restores the best validation checkpoint
#     test_accuracy = test_score_fn(model, test_loader)
#     test_scores.append(test_accuracy)


# # Final test results
# test_scores = torch.tensor(test_scores)

# print(
#     f"Test accuracy: {test_scores.mean():.4f} "
#     f"± {test_scores.std():.4f}")

# # Mean learning curves over the three seeds
# plot_learning_curves(histories)

# ---------------------------------------------- 2.3 ----------------------------------------------
# DEPTH EXPERIMENT
# depths = [1,2,3,4,5]
# results = []
# histories = []

# for d in depths:

#     val_scores = []
    
#     for seed in seeds:

#         set_seed(seed)


#         dim_layers = [64*64*3] + [64*3]*d + [10]

#         model = MLP(
#             dim_layers=dim_layers,
#             activation_fn=F.relu,
#             dropout_prob=0.0)

#         best_optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
#         best_scheduler = torch.optim.lr_scheduler.LinearLR(best_optimizer, start_factor=1.0, end_factor=0.1, total_iters=20)
#         best_epochs = 20
#         best_patience = 5

#         history = train(
#             model,
#             best_optimizer,
#             loss_fn,
#             train_loader,
#             val_score_fn,
#             epochs=best_epochs,
#             scheduler=best_scheduler,
#             patience=best_patience)

#         histories.append(history)

#         best_val_accuracy = max(history["val_score"])
#         val_scores.append(best_val_accuracy)

#         scores = torch.tensor(val_scores)

#         results.append({
#             "depth": d,
#             "mean": scores.mean().item(),
#             "std": scores.std().item()})

#         print(
#             f"{d:6d} | {scores.mean():.4f} ± {scores.std():.4f}")
        
# # Select the best configuration using mean validation accuracy
# best_result = max(results, key=lambda x: x["mean"])
# print (f"\nBest configuration:")
# print(f"Depth: {best_result['depth']}")

# WIDTH EXPERIMENT
widths = [4,8,16,32,64]
results = []
histories = []

for w in widths:

    val_scores = []
    
    for seed in seeds:

        set_seed(seed)


        dim_layers = [64*64*3] + [64*w] + [10]

        model = MLP(
            dim_layers=dim_layers,
            activation_fn=F.relu,
            dropout_prob=0.0)

        best_optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        best_scheduler = torch.optim.lr_scheduler.LinearLR(best_optimizer, start_factor=1.0, end_factor=0.1, total_iters=20)
        best_epochs = 20
        best_patience = 5

        history = train(
            model,
            best_optimizer,
            loss_fn,
            train_loader,
            val_score_fn,
            epochs=best_epochs,
            scheduler=best_scheduler,
            patience=best_patience)

        histories.append(history)

        best_val_accuracy = max(history["val_score"])
        val_scores.append(best_val_accuracy)

        scores = torch.tensor(val_scores)

        results.append({
            "width": w,
            "mean": scores.mean().item(),
            "std": scores.std().item()})

        print(
            f"{w:6d} | {scores.mean():.4f} ± {scores.std():.4f}")
        
# Select the best configuration using mean validation accuracy
best_result = max(results, key=lambda x: x["mean"])
print (f"\nBest configuration:")
print(f"Width: {best_result['width']}")