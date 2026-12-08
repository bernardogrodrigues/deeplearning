import re
import math
from collections import Counter
import torch
from torch import nn

from data import channel_stats, caption_loaders, image_datasets
from load_data import CLASSES, load_coco_dominant10

from train import get_device, set_seed
from metrics import bleu4
from models import CNN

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
            counter.update(tokenize(caption)) # counter for every word in train_captions
    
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

    vocab_size = len(word2idx)
    print(f"Vocabulary Size: {vocab_size}")
    train_loader, val_loader, test_loader = caption_loaders(data, batch_size=64, pad_id=0, encode=encode)


    pad_idx = word2idx["<pad>"]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]
    unk_idx = word2idx["<unk>"]
    total_val_tokens = 0
    unk_val_tokens = 0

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
def load_pretrained_encoder(weights_path: str = "pretrained_cnn.pt", freeze: bool = True):
    # Instantiate the same CNN architecture used in part2.py and load saved weights
    cnn = CNN(dropout=0.3, gap=True)
    cnn.load_state_dict(torch.load(weights_path, map_location="cpu"))

    # Remove the final classification head so the CNN outputs image feature vectors
    last_name, last_module = list(cnn.named_children())[-1]
    if isinstance(last_module, nn.Sequential):
        layers = list(last_module.children())
        while layers and not isinstance(layers[-1], nn.Linear):
            layers.pop()
        if layers and isinstance(layers[-1], nn.Linear):
            layers.pop()
        setattr(cnn, last_name, nn.Sequential(*layers) if layers else nn.Identity())
    else:
        setattr(cnn, last_name, nn.Identity())

    # Infer output feature dimension with a dummy forward pass
    cnn.eval()
    with torch.no_grad():
        feat_dim = cnn(torch.zeros(1, 3, 64, 64)).shape[1]

    # Freeze encoder weights so only the projection and RNN decoder are trained
    if freeze:
        for param in cnn.parameters():
            param.requires_grad = False

    return cnn, feat_dim


def build_captioner(encoder, feat_dim: int, vocab_size: int, embed_dim: int = 256,
                    hidden_size: int = 256, pad_idx: int = 0, dropout: float = 0.3) -> nn.ModuleDict:
    # Store all submodules in an nn.ModuleDict (no custom class needed)
    return nn.ModuleDict({
        "encoder": encoder,
        "init_h": nn.Linear(feat_dim, hidden_size),
        "embedding": nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx),
        "drop": nn.Dropout(dropout),
        "gru": nn.GRU(embed_dim, hidden_size, batch_first=True),
        "fc_out": nn.Linear(hidden_size, vocab_size),
    })


def captioner_forward(model: nn.ModuleDict, images: torch.Tensor, captions: torch.Tensor, freeze_encoder: bool = True) -> torch.Tensor:
    # Keep frozen encoder in eval mode so dropout/batchnorm layers do not add noise
    if freeze_encoder:
        model["encoder"].eval()

    # Extract image features and project them to the initial GRU hidden state h0
    img_feats = model["encoder"](images)                               # (B, feat_dim)
    h0 = torch.tanh(model["init_h"](img_feats)).unsqueeze(0)           # (1, B, hidden_size)

    # Embed input tokens and run the GRU decoder
    embeds = model["drop"](model["embedding"](captions))               # (B, T, embed_dim)
    outputs, _ = model["gru"](embeds, h0)                              # (B, T, hidden_size)
    logits = model["fc_out"](model["drop"](outputs))                   # (B, T, vocab_size)
    return logits


@torch.no_grad()
def greedy_decode(model: nn.ModuleDict, image: torch.Tensor, bos_idx: int, eos_idx: int, max_len: int = 25) -> list[int]:
    # Generate a single caption autoregressively using argmax at each step
    model.eval()
    img_feat = model["encoder"](image)                                 # (1, feat_dim)
    h = torch.tanh(model["init_h"](img_feat)).unsqueeze(0)             # (1, 1, hidden_size)

    curr_token = torch.tensor([[bos_idx]], device=image.device)
    generated_ids = []

    for _ in range(max_len):
        embed = model["embedding"](curr_token)                         # (1, 1, embed_dim)
        out, h = model["gru"](embed, h)                                # (1, 1, hidden_size)
        logits = model["fc_out"](out[:, -1, :])                        # (1, vocab_size)
        next_id = logits.argmax(dim=-1).item()

        if next_id == eos_idx:
            break
        generated_ids.append(next_id)
        curr_token = torch.tensor([[next_id]], device=image.device)

    return generated_ids


# ------------------------------- TRAINING & EVALUATION -------------------------------
def run_epoch(model: nn.ModuleDict, loader, criterion, pad_idx: int, device, optimizer=None, freeze_encoder: bool = True, idx2word=[]) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.set_grad_enabled(is_train):
        for images, captions in loader:
            images, captions = images.to(device), captions.to(device)

            # Teacher forcing: shift inputs and targets by one position
            inputs = captions[:, :-1].contiguous()
            targets = captions[:, 1:].contiguous()

            logits = captioner_forward(model, images, inputs, freeze_encoder=freeze_encoder)
            loss_sum = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            n_tokens = (targets != pad_idx).sum().item()
            if is_train:
                optimizer.zero_grad()
                (loss_sum / n_tokens).backward()
                optimizer.step()

            total_loss += loss_sum.item()
            total_tokens += n_tokens

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def evaluate_bleu4(model: nn.ModuleDict, data: dict, split: str, mean, std, word2idx: dict[str, int], idx2word: dict[int, str], device) -> float:
    # Evaluate once per unique image against all 5 reference captions
    img_ds = image_datasets(data, mean=mean, std=std)[split]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]

    candidates = []
    references = []

    for i in range(len(img_ds)):
        img, _ = img_ds[i]
        pred_ids = greedy_decode(model, img.unsqueeze(0).to(device), bos_idx, eos_idx)
        pred_tokens = [idx2word[idx] for idx in pred_ids]
        ref_tokens_list = [tokenize(ref) for ref in data[split]["captions"][i]]

        candidates.append(pred_tokens)
        references.append(ref_tokens_list)

    return bleu4(candidates, references)


def plot_training_curves(history: dict[str, list[float]]):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Token-Level Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_ppl"], label="Train Perplexity")
    axes[1].plot(epochs, history["val_ppl"], label="Val Perplexity")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_title("Token-Level Perplexity")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("captioner_curves.png", dpi=150)
    plt.show()


def show_test_examples(model: nn.ModuleDict, data: dict, mean, std, word2idx: dict[str, int], idx2word: dict[int, str], device, indices=None):
    # Plot 8 test images with their generated captions and print ground-truth references
    if indices is None:
        indices = [0, 1, 2, 3, 4, 5, 6, 7]

    img_ds = image_datasets(data, mean=mean, std=std)["test"]
    bos_idx = word2idx["<bos>"]
    eos_idx = word2idx["<eos>"]

    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)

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

def debug_decode(model, data, mean, std, word2idx, idx2word, device, n=5):
    img_ds = image_datasets(data, mean=mean, std=std)["validation"]
    bos, eos = word2idx["<bos>"], word2idx["<eos>"]
    for i in range(n):
        img, _ = img_ds[i]
        ids = greedy_decode(model, img.unsqueeze(0).to(device), bos, eos)
        print(f"  [{i}] {' '.join(idx2word[j] for j in ids)}")
    model.train()

def part3_2():
    set_seed(0)
    # device = get_device()
    device = torch.device("cpu")
    print(f"device: {device}")
    data = load_coco_dominant10()

    # Reuse the exact training normalization statistics from part2.py
    mean, std = channel_stats(data["train"]["images"])
    word2idx, idx2word = build_vocab(data["train"]["captions"])
    encode = make_encoder_fn(word2idx)
    pad_idx = word2idx["<pad>"]

    train_loader, val_loader, _ = caption_loaders(
        data, encode=encode, pad_id=pad_idx, batch_size=64, mean=mean, std=std, flip=True
    )

    # Build captioner on top of the pretrained CNN encoder
    freeze_encoder = True
    encoder, feat_dim = load_pretrained_encoder("pretrained_cnn.pt", freeze=freeze_encoder)
    model = build_captioner(
        encoder=encoder,
        feat_dim=feat_dim,
        vocab_size=len(word2idx),
        embed_dim=256,
        hidden_size=256,
        pad_idx=pad_idx,
        dropout=0.3,
    ).to(device)

    # Ignore <pad> tokens and sum token losses for exact epoch-level averaging
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, reduction="sum")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)

    epochs = 20
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "train_ppl": [], "val_ppl": []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_ppl = run_epoch(model, train_loader, criterion, pad_idx, device, optimizer, freeze_encoder, idx2word)
        val_loss, val_ppl = run_epoch(model, val_loader, criterion, pad_idx, device, optimizer=None, freeze_encoder=freeze_encoder)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_ppl"].append(tr_ppl)
        history["val_ppl"].append(val_ppl)

        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {tr_loss:.4f} (PPL: {tr_ppl:.2f}) | Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f})")

        # Checkpoint the model with the lowest validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_captioner.pt")
            
        debug_decode(model, data, mean, std, word2idx, idx2word, device, n=5)
        

    # # Load best checkpoint for final evaluation
    model.load_state_dict(torch.load("best_captioner.pt", map_location=device))
    plot_training_curves(history)

    val_bleu = evaluate_bleu4(model, data, "validation", mean, std, word2idx, idx2word, device)
    test_bleu = evaluate_bleu4(model, data, "test", mean, std, word2idx, idx2word, device)
    print(f"Validation BLEU-4: {val_bleu:.4f}")
    print(f"Test BLEU-4:       {test_bleu:.4f}\n")

    # Inspect examples to select good and bad cases for the report
    show_test_examples(model, data, mean, std, word2idx, idx2word, device, indices=list(range(16)))

# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    part3_2()