"""Project design: illumination-guided adaptive attention (IGAA).
Operate on the deepest ReLU feature only. The scalar budget limits the
relative L1 change across channels at each location, not prediction error.
"""
import torch
from torch import nn
import torch.nn.functional as F


class Fusion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ('A4', 'A5', 'A6'):
            raise ValueError(mode)
        self.mode = mode
        self.capture = False
        self.control = 'normal'
        if mode != 'A4':
            # Shared A5/A6 proposal from feature evidence and CBAM disagreement.
            self.proposal = nn.Sequential(
                nn.Conv2d(4, 12, 3, padding=1), nn.SiLU(),
                nn.Conv2d(12, 1, 1), nn.Sigmoid())
        if mode == 'A6':
            self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])
            self.register_buffer('rgb', torch.tensor([.299,.587,.114])[None,:,None,None])

    def risk(self, image, shape):
        # Reconstruct the post-augmentation RGB input. No access to clean RGB.
        lum = ((image*self.std+self.mean).clamp(0,1)*self.rgb).sum(1,keepdim=True)
        mu = F.adaptive_avg_pool2d(lum, shape)
        var = (F.adaptive_avg_pool2d(lum.square(),shape)-mu.square()).clamp_min(0)
        # A dark patch or a mixture of shadows and concentrated lights
        # should preserve a stronger identity path than a uniformly lit patch.
        return ((1-mu).square()+2*var).clamp(0,1)

    def forward(self, feature, attended, image):
        delta = attended-feature
        if self.mode == 'A4':
            return feature + .5*delta
        mag = feature.abs().mean(1,True)
        diff = delta.abs().mean(1,True)
        demand = diff/(mag+1e-6)
        evidence = torch.cat((mag,feature.amax(1,True),diff,demand),dim=1)
        proposed = self.proposal(evidence)
        gate = proposed
        if self.mode == 'A6':
            risk = self.risk(image,feature.shape[-2:])
            if self.control == 'shuffle':
                risk = risk.roll(risk.shape[-1]//2,dims=-1)
            elif self.control == 'uniform':
                risk = risk.mean((2,3),keepdim=True).expand_as(risk)
            budget = .85-.70*risk
            if self.control != 'off':
                # Project the proposal onto the feasible interval. Only
                # constrain cells whose proposed relative change exceeds B.
                gate = torch.minimum(proposed,budget/demand.clamp_min(1e-6))
            if self.capture:
                self.trace = {k:v.detach() for k,v in dict(
                    risk=risk, budget=budget, demand=demand,
                    proposed=proposed, gate=gate).items()}
        return feature + gate*delta
