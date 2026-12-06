import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

class MLP(nn.Module):
    def __init__(self, dim_layers, activation_fn=F.relu, output_fn=F.log_softmax, dropout_prob=0.0):
        super(MLP, self).__init__()
        self.activation_fn = activation_fn
        self.output_fn = output_fn
        self.dropout_prob = nn.Dropout(dropout_prob)

        # define layers
        self.layers = nn.ModuleList([
            nn.Linear(dim_layers[i], dim_layers[i + 1]) for i in range(len(dim_layers) - 1)
        ])

    def forward(self, X):
        X = X.reshape(X.shape[0], -1)   # [B, 3, 64, 64] -> [B, 12288]

        for layer in self.layers[:-1]:
            X = layer(X)
            X = self.activation_fn(X)
            X = self.dropout_prob(X)

        X = self.layers[-1](X)

        return self.output_fn(X, dim=1)
class CNN(nn.Module):
    def __init__(self, dropout=0.0, gap=False):
        super().__init__()
        ch = [3, 32, 64, 128]
        self.convs = nn.ModuleList(nn.Conv2d(ch[i], ch[i + 1], 3, padding=1) for i in range(3))
        self.bns = nn.ModuleList(nn.BatchNorm2d(ch[i + 1]) for i in range(3))
        self.drop = nn.Dropout(dropout)
        self.gap = gap
        self.fc = nn.Linear(128 if gap else 128 * 8 * 8, 10)

    def forward(self, x):
        x = x.reshape(-1, 3, 64, 64)
        for conv, bn in zip(self.convs, self.bns):
            x = F.max_pool2d(F.relu(bn(conv(x))), 2)     # channel size: 64 -> 32 -> 16 -> 8 
        x = x.mean(dim=(2, 3)) if self.gap else x.flatten(1)
        return F.log_softmax(self.fc(self.drop(x)), dim=1)