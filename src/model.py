import hashlib
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
from fusion import Fusion


class CBAM(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = nn.Sequential(nn.Conv2d(512,32,1), nn.ReLU(), nn.Conv2d(32,512,1))
        self.spatial = nn.Conv2d(2,1,7,padding=3)

    def forward(self,x):
        avg = self.channel(x.mean((2,3),keepdim=True))
        maximum = self.channel(x.amax((2,3),keepdim=True))
        x = x * (avg+maximum).sigmoid()
        pooled = torch.cat([x.mean(1,True),x.amax(1,True)],1)
        return x * self.spatial(pooled).sigmoid()


def block(c,d):
    layers = []
    for channels in (c,d):
        layers.extend([nn.Conv2d(channels,d,3,padding=1,bias=False),
                       nn.BatchNorm2d(d),nn.ReLU(inplace=True)])
    return nn.Sequential(*layers)


class UNet(nn.Module):
    def __init__(self,attention=False,pretrained=True,fusion=None):
        super().__init__()
        r = resnet18()
        if pretrained:
            path = Path('data/resnet18.pth')
            assert hashlib.sha256(path.read_bytes()).hexdigest().startswith('f37072fd')
            r.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.encoder = nn.ModuleList([nn.Sequential(r.conv1,r.bn1,r.relu),
            nn.Sequential(r.maxpool,r.layer1),r.layer2,r.layer3,r.layer4])
        self.decoder = nn.ModuleList([block(768,256),block(384,128),
                                      block(192,64),block(128,32)])
        self.head = nn.Conv2d(32,11,1)
        self.attention = CBAM() if attention or fusion else nn.Identity()
        self.fusion = Fusion(fusion) if fusion else None

    def forward(self,x):
        image = x
        size = x.shape[-2:]
        features = []
        for layer in self.encoder:
            x = layer(x)
            features.append(x)
        deep = features.pop()
        x = self.attention(deep)
        if self.fusion is not None:
            x = self.fusion(deep,x,image)
        for layer,skip in zip(self.decoder,reversed(features)):
            x = F.interpolate(x,skip.shape[-2:],mode='bilinear',align_corners=False)
            x = layer(torch.cat([x,skip],1))
        return self.head(F.interpolate(x,size,mode='bilinear',align_corners=False))
