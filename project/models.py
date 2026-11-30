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