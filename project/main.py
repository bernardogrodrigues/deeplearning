import torch
from torch import nn
import torch.nn.functional as F

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats, image_loaders
from train import train, get_device, set_seed
from models import MLP
from utils import test_score_fn, plot_history
from metrics import confusion_matrix, per_class_accuracy

SEEDS = [0, 1, 2]
criterion = nn.NLLLoss()

# ------------------------------- DATA -------------------------------
print(f"Device: {get_device()}")
data = load_coco_dominant10()
mean, std = channel_stats(data["train"]["images"])
train_loader, val_loader, test_loader = image_loaders(data, batch_size=64, mean=mean, std=std)


def data_info():
    for split in data:
        counts = torch.bincount(data[split]["labels"])
        print(f"\n{split.upper()} | images {tuple(data[split]['images'].shape)} "
              f"| labels {tuple(data[split]['labels'].shape)}")
        print("  " + ", ".join(f"{c}: {counts[i].item()}" for i, c in enumerate(CLASSES)))
    print(f"\nNormalization (train) | mean: {mean} | std: {std}")


# ------------------------------- BASE -------------------------------
def loss_fn(model, batch):
    images, labels = batch
    return criterion(model(images), labels)


def val_score_fn(model):
    return test_score_fn(model, val_loader)


def make_scheduler(optimizer, name, epochs):
    S = torch.optim.lr_scheduler
    if name == "StepLR":
        return S.StepLR(optimizer, step_size=10, gamma=0.3)
    if name == "LinearLR":
        return S.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=epochs)
    if name == "Cosine":
        return S.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "WarmRestarts":
        return S.CosineAnnealingWarmRestarts(optimizer, T_0=epochs)
    return None  # "None"


def fmt(scores):
    t = torch.tensor(scores)
    return f"{t.mean():.4f} ± {t.std():.4f}"


def run(depth=1, width=3, lr=0.01, dropout=0.0, opt="SGD", sched="LinearLR",
        epochs=20, patience=5, test=False):
    """Treina nas 3 seeds. Os argumentos são a config por defeito; muda só o que queres variar.
    width: cada camada escondida tem 64*width neurónios."""
    val_scores, test_scores, histories = [], [], []
    for seed in SEEDS:
        set_seed(seed)
        model = MLP([64 * 64 * 3] + [64 * width] * depth + [10],
                    activation_fn=F.relu, dropout_prob=dropout)
        optimizer = getattr(torch.optim, opt)(model.parameters(), lr=lr)
        scheduler = make_scheduler(optimizer, sched, epochs)
        history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                        epochs=epochs, scheduler=scheduler, patience=patience, verbose=test)
        histories.append(history)
        val_scores.append(max(history["val_score"]))
        if test:
            test_scores.append(test_score_fn(model, test_loader))
    return val_scores, test_scores, histories, model


def sweep(param, values, **fixed):
    """Varia um parâmetro; o resto fica por defeito (ou o que passares em **fixed)."""
    best_value, best_mean = None, -1
    for v in values:
        val_scores = run(**fixed, **{param: v})[0]
        print(f"{param}={v} | {fmt(val_scores)}")
        mean_score = sum(val_scores) / len(val_scores)
        if mean_score > best_mean:
            best_value, best_mean = v, mean_score
    print(f"Melhor {param}: {best_value}\n")
    return best_value


def final(**cfg):
    _, test_scores, histories, model = run(test=True, **cfg)
    print(f"Test accuracy: {fmt(test_scores)}")
    plot_history(histories)
    return model

def get_confusion_matrix(model, test_loader):
    model.eval()

    device = next(model.parameters()).device
    model.to(device)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            predicted_labels = torch.argmax(predictions, dim=1)

    return confusion_matrix(predicted_labels, labels, num_classes=len(CLASSES))

def get_per_class_accuracy(model, test_loader):
    model.eval()

    device = next(model.parameters()).device
    model.to(device)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            predicted_labels = torch.argmax(predictions, dim=1)

    return per_class_accuracy(predicted_labels, labels, num_classes=len(CLASSES))

# ------------------------------- EXERCISES -------------------------------
def ex_2_1():
    set_seed(0)
    model = MLP([64 * 64 * 3, 10])  # no hidden layers, no dropout
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    history = train(model, optimizer, loss_fn, train_loader, val_score_fn, epochs=20)
    plot_history(history)
    print(f"Test accuracy: {test_score_fn(model, test_loader):.4f}")


# def ex_2_2_opt_sched():
#     for opt in ["SGD", "Adam", "AdamW"]:
#         print(opt)
#         sweep("sched", ["None", "StepLR", "LinearLR", "Cosine", "WarmRestarts"],
#               opt=opt)

def ex_2_2_opt_sched():
    LR = {"SGD": 0.01, "Adam": 1e-4, "AdamW": 1e-4}
    SCHEDS = ["None", "StepLR", "Cosine", "LinearLR"]
    for opt, lr in LR.items():
        print(f"{opt} (lr={lr})")
        sweep("sched", SCHEDS, opt=opt, lr=lr)

def ex_2_2_epochs_patience():
    for epochs in [20, 30, 40, 50]:
        print(f"epochs={epochs}")
        sweep("patience", [3, 5, 7, 9, 11, 13, 15, 17, 19], epochs=epochs)

def ex_2_3_final():
    model = final(depth=1, width=5, lr=0.005, dropout=0)  # final config
    print("Test accuracy:", test_score_fn(model, test_loader))

    print("Confusion Matrix:")
    cm = get_confusion_matrix(model, test_loader)   
    print(cm)

    print("Per-Class Accuracy:")
    per_class_acc = get_per_class_accuracy(model, test_loader)
    print(per_class_acc)


# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    # data_info()
    #ex_2_1()
    ex_2_2_opt_sched()
    #ex_2_2_epochs_patience()
    # final()                                    # 2.2: config por defeito
    # sweep("depth", [1, 2, 3, 4, 5])
    # sweep("width", [2, 3, 4, 5, 6])
    # sweep("lr", [0.001, 0.005, 0.01, 0.05, 0.1, 0.5])
    # sweep("dropout", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # ex_2_3_final()