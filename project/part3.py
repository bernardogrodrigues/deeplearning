import re
from collections import Counter
import torch
from data import channel_stats, caption_loaders
from load_data import CLASSES, load_coco_dominant10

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
    print(data["train"]["captions"])
    word2idx, idx2word = build_vocab(data["train"]["captions"])

    def encode(caption: str) -> list[int]:
        tokens = tokenize(caption)
        unk_idx = word2idx["<unk>"]
        token_ids = [word2idx.get(tok, unk_idx) for tok in tokens]
        return [word2idx["<bos>"]] + token_ids + [word2idx["<eos>"]]

    vocab_size = len(word2idx)
    print(f"Vocabulary Size: {vocab_size}")
    train_loader, val_loader, test_loader = caption_loaders(data, batch_size=64, pad_id=0, encode=encode)


    # unk_idx = word2idx["<unk>"]
    # total_val_tokens = 0
    # unk_val_tokens = 0

    # for caption in val_captions:
    #     content_ids = encode(caption, word2idx)[1:-1]  # ohne <bos> und <eos>
    #     total_val_tokens += len(content_ids)
    #     unk_val_tokens += sum(1 for idx in content_ids if idx == unk_idx)

    # unk_fraction = unk_val_tokens / total_val_tokens
    # print(f"Validation <unk> fraction: {unk_fraction:.4f} ({unk_fraction * 100:.2f}%)")

    # # Verteilung der Caption-Längen (inkl. <bos> und <eos>)
    # train_lengths = torch.tensor([len(encode(c)) for c in train_captions], dtype=torch.float32)

    # print(f"Min length:    {int(train_lengths.min().item())}")
    # print(f"Median length: {train_lengths.median().item():.1f}")
    # print(f"Mean length:   {train_lengths.mean().item():.2f}")
    # print(f"95% Quantile:  {torch.quantile(train_lengths, 0.95).item():.1f}")
    # print(f"Max length:    {int(train_lengths.max().item())}")


# ------------------------------- RUN SELECTED CONFIGURATION -------------------------------
if __name__ == "__main__":
    part3_1()