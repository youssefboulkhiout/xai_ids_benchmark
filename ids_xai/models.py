"""Deep-learning architectures (CNN, LSTM, Transformer, ResNet, DenseNet) and
the tunable ResNet/DenseNet variants used by the HPO protocol.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, F)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)     


class LSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


class Transformer(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 128)
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, 
            dim_feedforward=256, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(128)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)  # (B, 1, 128)
        x = self.transformer(x).squeeze(1)
        x = self.norm(x)
        return self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
    def forward(self, x):
        return F.relu(x + self.net(x))


class ResNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 128)
        self.block1 = ResBlock(128)
        self.block2 = ResBlock(128)
        self.block3 = ResBlock(128)
        self.fc_out = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc_out(x)


class DenseBlock(nn.Module):
    def __init__(self, in_dim, growth=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, growth), nn.ReLU())
        self.growth = growth
    def forward(self, x):
        out = self.fc(x)
        return torch.cat([x, out], dim=1)


class DenseNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 64)
        self.block1 = DenseBlock(64, 64)     
        self.block2 = DenseBlock(128, 64)   
        self.block3 = DenseBlock(192, 64)    
        self.fc_out = nn.Linear(256, num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc_out(x)


class ResNetH(nn.Module):
    """ResNet with tunable width / depth / dropout (HPO)."""
    def __init__(self, input_dim, num_classes, width=128, n_blocks=3, dropout=0.2):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, width)
        blocks = []
        for _ in range(n_blocks):
            b = ResBlock(width); b.net[3] = nn.Dropout(dropout); blocks.append(b)
        self.blocks = nn.Sequential(*blocks)
        self.fc_out = nn.Linear(width, num_classes)
    def forward(self, x):
        return self.fc_out(self.blocks(F.relu(self.fc_in(x))))


class DenseNetH(nn.Module):
    """DenseNet with tunable growth rate / number of blocks (HPO)."""
    def __init__(self, input_dim, num_classes, growth=64, n_blocks=3):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, growth)
        self.blocks = nn.ModuleList([DenseBlock(growth * (i + 1), growth) for i in range(n_blocks)])
        self.fc_out = nn.Linear(growth * (n_blocks + 1), num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        for b in self.blocks: x = b(x)
        return self.fc_out(x)
