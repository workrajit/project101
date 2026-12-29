import torch.nn as nn
import torch.nn.functional as F

FEAT = 64


class SmallCNN(nn.Module):
    """CNN backbone + linear classifier. No BatchNorm: its running statistics
    would drift between tasks outside the reach of any weight penalty."""

    def __init__(self, channels, classes):
        super().__init__()
        self.c1 = nn.Conv2d(channels, 16, 5, stride=2, padding=2)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 32, 3, padding=1)
        self.fc = nn.Linear(32 * 9, FEAT)
        self.head = nn.Linear(FEAT, classes)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.c2(F.relu(self.c1(x)))), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return F.relu(self.fc(x.flatten(1)))

    def forward(self, x):
        return self.head(self.features(x))
