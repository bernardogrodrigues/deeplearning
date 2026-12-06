import re
from collections import Counter
import torch
from data import channel_stats, caption_loaders
from load_data import CLASSES, load_coco_dominant10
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

def part3_1():
    data = load_coco_dominant10()
    word2idx, idx2word = build_vocab(data["train"]["captions"])

    def encode(caption: str) -> list[int]:
        tokens = tokenize(caption)
        unk_idx = word2idx["<unk>"]
        token_ids = [word2idx.get(tok, unk_idx) for tok in tokens]
        return [word2idx["<bos>"]] + token_ids + [word2idx["<eos>"]]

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
        # captions hat die Form (batch_size, max_seq_len)
        # <pad>, <bos> und <eos> ausmaskieren, damit nur echte Wort-Tokens gezählt werden
        content_mask = (captions != pad_idx) & (captions != bos_idx) & (captions != eos_idx)
        total_val_tokens += content_mask.sum().item()
        unk_val_tokens += (captions == unk_idx).sum().item()

    unk_fraction = unk_val_tokens / total_val_tokens
    print(f"Unknown fraction: {unk_fraction}")

    train_lengths_list = []
    for _, captions in train_loader:
        # Pro Zeile (Caption) alle Tokens zählen, die kein <pad> sind
        batch_lengths = (captions != pad_idx).sum(dim=1)
        train_lengths_list.append(batch_lengths)

    # Alle Batches zu einem 1D-Float-Tensor zusammenfügen -> das ist train_lengths
    train_lengths = torch.cat(train_lengths_list).to(torch.float32)

    # Kennzahlen ausgeben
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


# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    part3_1()