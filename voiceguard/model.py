import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, a,b,stride=2):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(a,a,3,stride,padding=1,groups=a,bias=False),
            nn.BatchNorm2d(a),nn.SiLU(),
            nn.Conv2d(a,b,1,bias=False),
            nn.BatchNorm2d(b),nn.SiLU()
        )
    def forward(self,x):return self.net(x)

class SpectralCNN(nn.Module):
    """Small dual-spectrum detector, designed for CPU/mobile-size inference."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(2,24,5,2,2,bias=False),nn.BatchNorm2d(24),nn.SiLU())
        self.blocks=nn.Sequential(Block(24,48),Block(48,80),Block(80,128),Block(128,128,1))
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.classifier=nn.Sequential(nn.Dropout(.25),nn.Linear(128*2,64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x):
        x=self.blocks(self.stem(x))
        v=torch.cat((x.mean(dim=(2,3)),x.amax(dim=(2,3))),dim=1)
        return self.classifier(v).squeeze(1)
