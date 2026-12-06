import matplotlib.pyplot as plt

import torch
from torch import nn
import torch.nn.functional as F

from load_data import CLASSES, load_coco_dominant10
from data import channel_stats, image_loaders
from train import train, get_device, set_seed
from models import MLP, CNN
from utils import predict_all, test_score_fn, plot_history, n_params
from metrics import accuracy, confusion_matrix, per_class_accuracy


# Reproducibility settings
torch.use_deterministic_algorithms(True)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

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

TRANSFORM = None                                 

def loss_fn(model, batch):
    images, labels = batch
    if TRANSFORM is not None:
        images = TRANSFORM(images)
    return criterion(model(images), labels)


def val_score_fn(model):
    return test_score_fn(model, val_loader, TRANSFORM)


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


def run(depth=1, width=3, lr=0.001, dropout=0.0, opt="SGD", sched="None",
        epochs=20, patience=5, test=False, model_type="mlp", gap=False, flip=False, momentum=0.0):
    tr_loader = (image_loaders(data, batch_size=64, mean=mean, std=std, flip=True)[0]
                 if flip else train_loader)
    val_scores, test_scores, histories, models = [], [], [], []
    for seed in SEEDS:
        set_seed(seed)
        if model_type == "cnn":
            model = CNN(dropout=dropout, gap=gap)
        else:
            model = MLP([64 * 64 * 3] + [64 * width] * depth + [10],
                        activation_fn=F.relu, dropout_prob=dropout)
        kw = dict(lr=lr)
        if opt == "SGD":
            kw["momentum"] = momentum              # só o SGD aceita momentum
        optimizer = getattr(torch.optim, opt)(model.parameters(), **kw)
        scheduler = make_scheduler(optimizer, sched, epochs)
        history = train(model, optimizer, loss_fn, tr_loader, val_score_fn,
                        epochs=epochs, scheduler=scheduler, patience=patience, verbose=test)
        histories.append(history)
        val_scores.append(max(history["val_score"]))
        models.append(model)
        if test:
            test_scores.append(test_score_fn(model, test_loader, TRANSFORM))
    return val_scores, test_scores, histories, models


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


def final(test=True, **cfg):
    _, test_scores, histories, models = run(test=test, **cfg)
    
    print(f"MLP | test accuracy: {fmt(test_scores)}")
    print(f"Test accuracy: {fmt(test_scores)}")
    plot_history(histories)
    return models  # Return the models from all seeds

def get_confusion_matrix(model, loader):
    p, y = predict_all(model, loader)
    return confusion_matrix(p, y, num_classes=len(CLASSES))

def get_per_class_accuracy(model, loader):
    p, y = predict_all(model, loader)
    return per_class_accuracy(p, y, num_classes=len(CLASSES))


def show_weights(model, titles, n=None, path=None):
    W = next(p for p in model.parameters() if p.ndim == 2).detach().cpu()  # 1.ª camada
    W = W[:n].view(-1, 3, 64, 64)
    W = (W - W.min()) / (W.max() - W.min())                                # para [0, 1]
    rows = len(W) // 5 + (len(W) % 5 > 0)
    fig, axes = plt.subplots(rows, 5, figsize=(10, 2.3 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, w, t in zip(axes.flat, W, titles):
        ax.imshow(w.permute(1, 2, 0))
        ax.set_title(t, fontsize=9)
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()

def shift_images(x, s):
    """Desloca s pixels na horizontal. Aceita (B, 12288) ou (B, 3, 64, 64)."""
    shape = x.shape
    x = x.view(-1, 3, 64, 64)
    x = torch.roll(x, shifts=s, dims=3)          # o que sai de um lado entra no out
    return x.view(shape)

PERM_SEED = 0                                    # seed da permutação (diz no relatório)
PERM = torch.randperm(64 * 64, generator=torch.Generator().manual_seed(PERM_SEED))

def permute_images(x, perm):
    shape = x.shape                                # (B, 12288) ou (B, 3, 64, 64)
    x = x.reshape(-1, 3, 64 * 64)[:, :, perm.to(x.device)]   # mesma perm nos 3 canais
    return x.reshape(shape)

def compare_params():
    models = {
        "Linear": MLP([64 * 64 * 3, 10]),
        "MLP":    MLP([64 * 64 * 3, 64 * 3, 10]),
        "CNN":    CNN(),
    }
    for name, m in models.items():
        print(f"{name:7s} | {n_params(m):>10,d}")

# ------------------------------- EXERCISES -------------------------------
def ex_2_1():
    val_scores, test_scores, histories, models = run(depth=0, lr=0.001, epochs=20, patience=20, test=True)
    
    plot_history(histories)
    print(f"Linear | validation accuracy: {fmt(val_scores)}")

    print(f"Linear | test accuracy: {fmt(test_scores)}")

    return models[0]          # seed 0, for show_weights

def ex_2_2_opt_sched():
    for opt in ["SGD", "Adam", "AdamW"]:
        print(opt)
        sweep("sched", ["None", "StepLR", "LinearLR", "Cosine", "WarmRestarts"],
              opt=opt)

def ex_2_2_epochs_patience():
    for epochs in [20, 30, 40, 50]:
        print(f"epochs={epochs}")
        sweep("patience", [3, 5, 7, 9, 11, 13, 15, 17, 19], epochs=epochs)

def ex_2_2_final():
    final(epochs=30, patience=9) 

def ex_2_3_final():
    _, test_scores, histories, models = run(test=True, depth=1, width=3, lr=0.001,
                                            dropout=0, epochs=30, patience=9)
    print(f"MLP | test accuracy: {fmt(test_scores)}")
    plot_history(histories)

    model = models[0]                                   # seed 0

    print("Confusion Matrix (seed 0):")
    print(get_confusion_matrix(model, test_loader))

    print("Per-Class Accuracy (seed 0):")
    print(get_per_class_accuracy(model, test_loader))

def ex_2_4_weights(n_hidden=15):
    linear = ex_2_1()                                   # linear, seed 0
    show_weights(linear, CLASSES, path="linear_templates.png")

    mlp = final(test=False, depth=1, width=3, lr=0.001, dropout=0, epochs=30, patience=9)  # MLP, seed 0
    show_weights(mlp[0], [f"h{i}" for i in range(n_hidden)], n=n_hidden, path="mlp_hidden.png")

def ex_2_4_shift(shifts=(0, 1, 2, 3, 4, 8, 16)):
    _, _, _, models = run(depth=1, width=3, lr=0.001, dropout=0, epochs=30, patience=9)
    res = torch.tensor([[float(test_score_fn(m, test_loader, lambda x: shift_images(x, s)))
                         for s in shifts] for m in models])
    mean, sd = res.mean(0), res.std(0)
    for s, m, d in zip(shifts, mean, sd):
        print(f"shift={s:2d} | {m:.4f} ± {d:.4f}")

    plt.errorbar(shifts, mean, yerr=sd, marker="o", capsize=3)
    plt.xlabel("Shift (pixels)")
    plt.ylabel("Test accuracy")
    plt.savefig("shift_mlp.png", dpi=150, bbox_inches="tight")
    plt.show()


def ex_2_4_permutation():
    global TRANSFORM
    TRANSFORM = lambda x: permute_images(x, PERM)
    try:
        _, test_scores, histories, _ = run(test=True, depth=1, width=3, lr=0.001,
                                           dropout=0, epochs=30, patience=9)
    finally:
        TRANSFORM = None                           # repõe, mesmo que dê erro
    print(f"Permuted pixels | test accuracy: {fmt(test_scores)}")
    plot_history(histories)


def ex_2_5_cnn():
    val_scores, test_scores, histories, models = run(**CNN_CFG, test=True)
    #plot_history(histories)

    print(f"CNN | validation accuracy: {fmt(val_scores)}")
    print(f"CNN | test accuracy: {fmt(test_scores)}")

    return models

def ex_2_5_shift(shifts=(0, 1, 2, 3, 4, 8, 16)):
    _, _, _, models = run(**CNN_CFG)
    res = torch.tensor([[float(test_score_fn(m, test_loader, lambda x: shift_images(x, s)))
                         for s in shifts] for m in models])
    mean, sd = res.mean(0), res.std(0)
    for s, m, d in zip(shifts, mean, sd):
        print(f"shift={s:2d} | {m:.4f} ± {d:.4f}")

    plt.errorbar(shifts, mean, yerr=sd, marker="o", capsize=3)
    plt.xlabel("Shift (pixels)")
    plt.ylabel("Test accuracy")
    plt.savefig("shift_cnn.png", dpi=150, bbox_inches="tight")
    plt.show()

def ex_2_5_permutation():
    global TRANSFORM
    TRANSFORM = lambda x: permute_images(x, PERM)
    try:
        _, test_scores, histories, _ = run(**CNN_CFG, test=True)
    finally:
        TRANSFORM = None                           # repõe, mesmo que dê erro
    print(f"Permuted pixels | test accuracy: {fmt(test_scores)}")
    plot_history(histories)


# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    # data_info()
    # ex_2_1()
    # ex_2_2_opt_sched()
    # ex_2_2_epochs_patience()
    # ex_2_2_final()                         # 2.2: final config for 2.2
    # sweep("depth", [1, 2, 3, 4, 5], epochs=30, patience=9)  # 2.3: vary depth
    # sweep("width", [2, 3, 4, 5, 6], epochs=30, patience=9)    # 2.3: vary width
    # sweep("lr", [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5], epochs=30, patience=9)  # 2.3: vary learning rate
    # sweep("dropout", [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], epochs=30, patience=9)  # 2.3: vary dropout
    # ex_2_3_final()
    # ex_2_4_weights(n_hidden=15)  # 2.4: show weights of linear and MLP models
    # ex_2_4_shift(shifts=(0, 1, 2, 3, 4, 8, 16))  # 2.4: test robustness to shifts
    # ex_2_4_permutation()  # 2.4: test robustness to pixel permutation
    # compare_params()
    # ex_2_5_cnn()  # 2.5: train and evaluate CNN
    #ex_2_5_shift(shifts=(0, 1, 2, 3, 4, 8, 16))  # 2.5: test robustness of CNN to shifts
    #ex_2_5_permutation()  # 2.5: test robustness of
    CNN_CFG = dict(model_type="cnn", opt="AdamW", lr=0.0005, dropout=0.0, epochs=50, patience=10, gap=False)
    CNN_CFG = dict(model_type="cnn", opt="AdamW",  dropout=0.0, epochs=50, patience=10, gap=False)
    BASE = {k: v for k, v in CNN_CFG.items()}      # a mesma config, sem repetir à mão

    #sweep("flip",    [False, True],            **BASE)
    #sweep("dropout", [0.0, 0.3, 0.5],          **BASE)
    # sweep("wd",      [0, 0.01, 0.05, 0.1],     **BASE)      # escala certa para AdamW
    sweep("lr",      [0.0002, 0.0005, 0.001],  **BASE)
    sweep("gap",     [False, True],            **BASE)
    sweep("sched",   ["None", "Cosine"],       **{**BASE, "patience": 50})