import math

import re
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F

from data import channel_stats, caption_loaders, image_datasets
from load_data import load_coco_dominant10

from train import set_seed, train, get_device
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from models import CNN, MLP, Captioner
from utils import plot_history, n_params

import matplotlib.pyplot as plt

# Tokenizer 
def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"([^\w\s])", r" \1 ", text)
    return text.split()

def build_vocab(train_captions: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    counter = Counter()
    min_freq = 3
    for image_caption in train_captions:
        for caption in image_caption:
            counter.update(tokenize(caption))                           # counter for every word in train_captions
    
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    word2idx = {token: idx for idx, token in enumerate(special_tokens)} # starts word2idx with <pad> : '0' ...
    
    for word, freq in counter.items():
        if freq >= min_freq and word not in word2idx:
            word2idx[word] = len(word2idx) # gives every word which word counter is higher then min_freq an id in word2idx
            
    idx2word = {idx: word for word, idx in word2idx.items()} # switches key and value from word2idx
    return word2idx, idx2word

def make_encoder_fn(word2idx: dict[str, int]):
    # Return a closure mapping a raw caption string to a list of token IDs
    unk_idx = word2idx["<unk>"]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]

    def encode(caption: str) -> list[int]:
        tokens = tokenize(caption)
        token_ids = [word2idx.get(tok, unk_idx) for tok in tokens]
        return [bos_idx] + token_ids + [eos_idx]

    return encode

def part3_1():
    data = load_coco_dominant10()
    word2idx, idx2word = build_vocab(data["train"]["captions"])
    encode = make_encoder_fn(word2idx)
    pad_idx = word2idx["<pad>"]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]
    unk_idx = word2idx["<unk>"]

    vocab_size = len(word2idx)
    print(f"Vocabulary Size: {vocab_size}")
    train_loader, val_loader, test_loader = caption_loaders(data, batch_size=64, pad_id=pad_idx, encode=encode)


    total_val_tokens = 0
    unk_val_tokens = 0

    for _, captions in val_loader:
        content_mask = (captions != pad_idx) & (captions != bos_idx) & (captions != eos_idx)
        total_val_tokens += content_mask.sum().item()
        unk_val_tokens += (captions == unk_idx).sum().item()

    unk_fraction = unk_val_tokens / total_val_tokens
    print(f"Unknown fraction: {unk_fraction}")

    train_lengths_list = []
    for _, captions in train_loader:
        batch_lengths = (captions != pad_idx).sum(dim=1) # count everthing thats not padding
        train_lengths_list.append(batch_lengths)

    train_lengths = torch.cat(train_lengths_list).to(torch.float32) # everything as one 1D tensor

    print(f"Min length:    {int(train_lengths.min().item())}")
    print(f"Median length: {train_lengths.median().item():.1f}")
    print(f"Mean length:   {train_lengths.mean().item():.2f}")
    print(f"95% Quantile:  {torch.quantile(train_lengths, 0.95).item():.1f}")
    print(f"Max length:    {int(train_lengths.max().item())}")

    plt.figure(figsize=(7, 4))
    plt.hist(train_lengths.tolist(), bins=range(int(train_lengths.min()), int(train_lengths.max()) + 2), edgecolor="black")
    plt.axvline(train_lengths.median().item(), color="red", linestyle="--", label=f"Median ({train_lengths.median().item():.0f})")
    plt.axvline(torch.quantile(train_lengths, 0.95).item(), color="orange", linestyle="--", label=f"95% Quantil ({torch.quantile(train_lengths, 0.95).item():.0f})")
    plt.xlabel("Caption length (tokens, incl. <bos> & <eos>)")
    plt.ylabel("Count")
    plt.title("Distribution of Training Caption Lengths")
    plt.legend()
    plt.tight_layout()
    plt.savefig("caption_lengths.png", dpi=150)
    plt.show()


# ------------------------------- PART 3.2: ENCODER & DECODER -------------------------------
def load_encoder(model_name: str = "cnn", freeze: bool = True, use_pretrain = True, width=3, depth=1):
    if model_name == "cnn":
        cnn = CNN(dropout=0.3, gap=True)
        if use_pretrain:
            cnn.load_state_dict(torch.load("pretrained_cnn.pt", map_location="cuda" if torch.cuda.is_available() else "cpu"))

        layers = []
        for conv, bn in zip(cnn.convs, cnn.bns):                # use convs and bns layers from the cnn
            layers += [conv, bn, nn.ReLU(), nn.MaxPool2d(2)] 
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten()]       # (B, 128, 8, 8) -> (B, 128)
        encoder = nn.Sequential(*layers)
    else:
        mlp = MLP([64 * 64 * 3] + [64 * width] * depth + [10],
                        activation_fn=F.relu, dropout_prob=0.0)
        if use_pretrain:
            mlp.load_state_dict(torch.load("pretrained_mlp.pt", map_location="cuda" if torch.cuda.is_available() else "cpu"))

        layers = [nn.Flatten()]
        for layer in mlp.layers[:-1]:                
            layers += [layer, nn.ReLU()] 
        encoder = nn.Sequential(*layers)

    encoder.eval()
    with torch.no_grad():
        feat_dim = encoder(torch.zeros(2, 3, 64, 64)).shape[1]

    if freeze:
        for param in encoder.parameters():
            param.requires_grad = False

    return encoder, feat_dim

@torch.no_grad()
def greedy_decode(self, image, bos_idx, eos_idx, max_len=25):
    self.eval()
    feats = self.encode_image(image)                                           # (1, feat_dim)
    h = torch.tanh(self.init_h(feats)).unsqueeze(0)                            # (1, 1, H)
    img_emb = self.img_proj(feats).unsqueeze(1)                                # (1, 1, E)

    token = torch.tensor([[bos_idx]], device=image.device)
    generated = []
    for _ in range(max_len):
        emb = self.embedding(token)                                            # (1, 1, E)
        out, h = self.gru(torch.cat([emb, img_emb], dim=-1), h)
        next_id = self.fc_out(out[:, -1, :]).argmax(dim=-1).item()
        if next_id == eos_idx:
            break
        generated.append(next_id)
        token = torch.tensor([[next_id]], device=image.device)
    return generated

@torch.no_grad()
def beam_search_decode(model, image, bos_idx, eos_idx, beam_size=3, max_len=25, length_penalty=1.0):
    model.eval()
    feats = model.encode_image(image)
    h0 = torch.tanh(model.init_h(feats)).unsqueeze(0)
    img_emb = model.img_proj(feats).unsqueeze(1)

    def norm_score(lp, n_tokens):
        return lp / (max(n_tokens, 1) ** length_penalty)

    beams = [(0.0, [bos_idx], h0)]           # (log_prob, tokens with <bos>, hidden)
    completed = []                           # (normalised score, tokens without <bos>/<eos>)

    for _ in range(max_len):
        candidates = []
        for lp, seq, h in beams:
            last = torch.tensor([[seq[-1]]], device=image.device)
            out, next_h = model.gru(torch.cat([model.embedding(last), img_emb], dim=-1), h)
            log_probs = F.log_softmax(model.fc_out(out[:, -1, :]), dim=-1).squeeze(0)
            top_lp, top_ids = torch.topk(log_probs, min(beam_size, log_probs.numel()))
            for t_lp, t_id in zip(top_lp.tolist(), top_ids.tolist()):
                if t_id == eos_idx:
                    completed.append((norm_score(lp + t_lp, len(seq)), seq[1:]))
                else:
                    candidates.append((lp + t_lp, seq + [t_id], next_h))

        if not candidates: # all beams are finished
            beams = []     
            break

        candidates.sort(key=lambda c: c[0], reverse=True)
        beams = candidates[:beam_size]

        # stop if the best completed is better than the best active
        if len(completed) >= beam_size:
            best_done = max(c[0] for c in completed)
            best_active = norm_score(beams[0][0], len(beams[0][1]) - 1)
            if best_done >= best_active:
                break

    # unfinished beams get added in comlpeted 
    for lp, seq, _ in beams:
        completed.append((norm_score(lp, len(seq)), seq[1:]))
    return max(completed, key=lambda c: c[0])[1]

def show_test_examples(model: nn.Module, data: dict, mean, std, word2idx: dict[str, int], idx2word: dict[int, str], device, indices=None):
    # Plot 8 test images with their generated captions and print ground-truth references
    if indices is None:
        indices = [0, 1, 2, 3, 4, 5, 6, 7]

    img_ds = image_datasets(data, mean=mean, std=std)["test"]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]

    mean_t = mean.detach().clone().view(3, 1, 1)
    std_t = std.detach().clone().view(3, 1, 1)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, idx in zip(axes.flat, indices):
        img, _ = img_ds[idx]
        pred_ids = greedy_decode(model, img.unsqueeze(0).to(device), bos_idx, eos_idx)
        pred_caption = " ".join(idx2word[i] for i in pred_ids)

        # Undo channel normalization for visualization
        vis_img = (img * std_t + mean_t).clamp(0.0, 1.0).permute(1, 2, 0)
        ax.imshow(vis_img)
        ax.set_title(pred_caption, fontsize=8, wrap=True)
        ax.axis("off")

        print(f"Test Image #{idx}:")
        print(f"  Generated: {pred_caption}")
        print(f"  Reference: {data['test']['captions'][idx][0]}\n")

    plt.tight_layout()
    plt.savefig("test_captions.png", dpi=150)
    plt.show()

def fmt(vals: list[float]) -> str:
    t = torch.tensor(vals, dtype=torch.float32)
    return f"{t.mean():.4f} ± {t.std():.4f}" if len(t) > 1 else f"{t.mean():.4f}"


def evaluate_models(models, val_scores, data, mean, std, word2idx, idx2word, device, split="test"):
    img_ds = image_datasets(data, mean=mean, std=std)[split]
    bos_idx, eos_idx = word2idx["<bos>"], word2idx["<eos>"]
    references = [[tokenize(ref) for ref in caps] for caps in data[split]["captions"]]
    labels = data[split]["labels"]

    val_ppls = [1.0 / s for s in val_scores]
    bleus, mentions, dist1, dist2, parameters = [], [], [], [], []

    for m in models:
        hypotheses = []
        for i in range(len(img_ds)):
            img, _ = img_ds[i]
            ids = greedy_decode(m, img.unsqueeze(0).to(device), bos_idx, eos_idx)
            hypotheses.append([idx2word[j] for j in ids])

        bleus.append(bleu4(hypotheses, references))
        mentions.append(class_mention_accuracy(hypotheses, labels))
        dist1.append(float(distinct_ngrams(hypotheses, 1)))
        dist2.append(float(distinct_ngrams(hypotheses, 2)))
        parameters.append(n_params(m))

    return {
        "val_ppl": val_ppls,
        "bleu4": bleus,
        "mention_acc": mentions,
        "distinct_1": dist1,
        "distinct_2": dist2,
        "parameters": parameters, 
    }
    
def plot_ppl_curves(histories, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for s, h in enumerate(histories):                      # eine Linie pro Seed
        ep = range(1, len(h["train_loss"]) + 1)
        first = (s == 0)
        val_loss = [-math.log(v) for v in h["val_score"]]
        axes[0].plot(ep, h["train_loss"], color="C0", alpha=0.8, label="Train" if first else None)
        axes[0].plot(ep, val_loss,        color="C1", alpha=0.8, label="Validation" if first else None)
        axes[1].plot(ep, [math.exp(x) for x in h["train_loss"]], color="C0", alpha=0.8, label="Train" if first else None)
        axes[1].plot(ep, [1.0 / v for v in h["val_score"]],      color="C1", alpha=0.8, label="Validation" if first else None)
    axes[0].set_title(f"{title}: token-level loss")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_title(f"{title}: perplexity")
    axes[1].set_ylabel("Perplexity")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()

def part3_2(epochs=40, patience=5, lr=0.01, freeze_encoder=True, use_pretrain=True, model_name="mlp", plot_perplexity=False):
    
    SEEDS = [0, 1, 2]
    device = get_device()
    # device = torch.device("cpu")
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    word2idx, idx2word = build_vocab(data["train"]["captions"])
    encode = make_encoder_fn(word2idx)
    pad_idx = word2idx["<pad>"]

    train_loader, val_loader, _ = caption_loaders(
        data, encode=encode, pad_id=pad_idx, batch_size=64, mean=mean, std=std, flip=True)

    def make_loss_fn(pad_idx):
        criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)  # reduction="mean" über Nicht-Pad-Tokens

        def loss_fn(model, batch):
            images, captions = batch
            logits = model(images, captions[:, :-1])
            return criterion(logits.reshape(-1, logits.size(-1)), captions[:, 1:].reshape(-1))

        return loss_fn
    
    def make_val_score_fn(val_loader, pad_idx, device):
        ce = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="sum")

        @torch.no_grad()
        def val_score_fn(model):
            model.eval()
            total, n = 0.0, 0
            for images, caps in val_loader:
                images, caps = images.to(device), caps.to(device)
                logits = model(images, caps[:, :-1])
                tgt = caps[:, 1:]
                total += ce(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1)).item()
                n += (tgt != pad_idx).sum().item()
            return math.exp(-total / n)                 # higher is better; perplexity = exp(-score)
        return val_score_fn

    loss_fn = make_loss_fn(pad_idx)
    
    val_score_fn = make_val_score_fn(val_loader, pad_idx, device)
    val_scores, histories, models = [], [], []

    for seed in SEEDS:
            set_seed(seed)
            # Modell, Optimizer und Scheduler für jeden Seed frisch initialisieren
            encoder, feat_dim = load_encoder(model_name, freeze=freeze_encoder, use_pretrain=use_pretrain)
            model = Captioner(encoder, feat_dim, len(word2idx), pad_idx=pad_idx, freeze_encoder=freeze_encoder).to(device)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
            history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                            epochs=epochs, patience=patience, device=device, verbose=True, scheduler=scheduler)
            histories.append(history)
            val_scores.append(max(history["val_score"]))
            models.append(model)
           
    if plot_perplexity: 
        tag = f"{model_name}_pre{use_pretrain}_frz{freeze_encoder}"
        plot_ppl_curves(histories, tag, f"ppl_curves_{tag}.png")

    metrics_val = evaluate_models(models, val_scores, data, mean, std, word2idx, idx2word, device, split="validation")
    metrics_test = evaluate_models(models, val_scores, data, mean, std, word2idx, idx2word, device, split="test")

    return histories, val_scores, models, metrics_val, metrics_test

def part3_3(epochs=40, patience=5, lr=0.001):
    
    configs = {
        "MLP (scratch)":        dict(model_name="mlp", use_pretrain=False, freeze_encoder=False),
        "CNN (scratch)":        dict(model_name="cnn", use_pretrain=False, freeze_encoder=False),
        "CNN (frozen pretr.)":  dict(model_name="cnn", use_pretrain=True,  freeze_encoder=True),
    }

    all_results = {}
    for name, cfg in configs.items():
        print(f"\n--- {name} ---")
        histories, _, _, metrics_val, metrics_test = part3_2(epochs=epochs, patience=patience, lr=lr, **cfg)
        plot_history(histories, bleu=True) 
        all_results[name] = metrics_val

    # table of mean and std of all seeds
    print("\nModel                 | Val PPL         | Val BLEU-4     | Mention Acc     | Distinct-1       | Parameters")
    print("-" * 92)
    for name, m in all_results.items():
        print(f"{name:21s} | {fmt(m['val_ppl']):15s} | {fmt(m['bleu4']):15s} | "
              f"{fmt(m['mention_acc']):15s} | {fmt(m['distinct_1']):15s} | {fmt(m['parameters'])}")

    return all_results


def evaluate_decoding_strategy(
    models: list,
    data: dict,
    mean,
    std,
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    device,
    decode_mode: str = "greedy",
    beam_size: int = 1,
    max_len: int = 25,
    split: str = "test",
    length_penalty: str = 1.0
) -> dict[str, list[float]]:
    
    # Evaluate one decoding setting across all trained seed models
    img_ds = image_datasets(data, mean=mean, std=std)[split]
    bos_idx, eos_idx = word2idx["<bos>"], word2idx["<eos>"]
    references = [[tokenize(ref) for ref in caps] for caps in data[split]["captions"]]

    bleus, avg_lens, dist1, dist2 = [], [], [], []

    for model in models:
        model.eval()
        hypotheses = []

        for i in range(len(img_ds)):
            img, _ = img_ds[i]
            inp = img.unsqueeze(0).to(device)

            if decode_mode == "greedy":
                pred_ids = greedy_decode(model, inp, bos_idx, eos_idx, max_len=max_len)
            else:
                pred_ids = beam_search_decode(
                    model, inp, bos_idx, eos_idx,
                    beam_size=beam_size, max_len=max_len, length_penalty=length_penalty)

            hypotheses.append([idx2word[idx] for idx in pred_ids])

        bleus.append(float(bleu4(hypotheses, references)))
        avg_lens.append(sum(len(h) for h in hypotheses) / len(hypotheses))
        dist1.append(float(distinct_ngrams(hypotheses, 1)))
        dist2.append(float(distinct_ngrams(hypotheses, 2)))

    return {
        "bleu4": bleus,
        "avg_len": avg_lens,
        "distinct_1": dist1,
        "distinct_2": dist2,
    }


def part3_4(epochs: int = 40, patience: int = 5, lr: float = 0.001):
    # compare greedy vs. beam search settings
    # device = get_device()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    word2idx, idx2word = build_vocab(data["train"]["captions"])

    _, _, models, _, _ = part3_2(
        epochs=epochs, patience=patience, lr=lr,
        freeze_encoder=False, use_pretrain=False, model_name="cnn")
        

    def fmt(vals: list[float]) -> str:
        t = torch.tensor(vals, dtype=torch.float32)
        return f"{t.mean():.4f} ± {t.std():.4f}" if len(t) > 1 else f"{t.mean():.4f}"

    settings = [
        ("Greedy",                      dict(decode_mode="greedy")),
        ("Beam=1 (log-prob)",           dict(decode_mode="beam", beam_size=1, length_penalty=0.0)),
        ("Beam=3 (log-prob)",           dict(decode_mode="beam", beam_size=3, length_penalty=0.0)),
        ("Beam=5 (log-prob)",           dict(decode_mode="beam", beam_size=5, length_penalty=0.0)),
        ("Beam=3 (log-prob/length)",    dict(decode_mode="beam", beam_size=3, length_penalty=1.0)),
        ("Beam=5 (log-prob/length)",    dict(decode_mode="beam", beam_size=5, length_penalty=1.0)),
    ]
    
    header = (f"{'Decoding Strategy':<26} | {'BLEU-4':<16} | {'Avg Length':<16} | "
            f"{'Distinct-1':<16} | {'Distinct-2':<16}")

    results = {"validation": {}, "test": {}}
    for label, cfg in settings:
        for split in ("validation", "test"):
            results[split][label] = evaluate_decoding_strategy(
                models, data, mean, std, word2idx, idx2word, device, split=split, **cfg)

    for split in ("validation", "test"):
        print(f"\n=== {split.upper()} ===")
        print(header)
        print("-" * len(header))
        for label, res in results[split].items():
            print(f"{label:<26} | {fmt(res['bleu4']):<16} | {fmt(res['avg_len']):<16} | "
                f"{fmt(res['distinct_1']):<16} | {fmt(res['distinct_2']):<16}")

    torch.save({"results": results}, "part3_4_results.pt")
    # Sanity-Check: Beam=1 has to be the same as greedy
    for split in ("validation", "test"):
        assert results[split]["Greedy"]["bleu4"] == results[split]["Beam=1 (log-prob)"]["bleu4"], \
            "Beam=1 not same as greedy"
    return results

# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    # print("part1")
    # part3_1()
    # print("part2")
    # part3_2(epochs=40, patience=5, lr=0.001, freeze_encoder=True, use_pretrain=True, model_name="cnn", plot_perplexity=True)
    # print("part3")
    # part3_3(epochs=40, patience=5, lr=0.001)
    print("part4")
    part3_4(epochs=40, patience=5, lr=0.001)
    