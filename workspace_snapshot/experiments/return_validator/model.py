"""Small return-time actor and value baseline; actions are reject-to-RL and adopt."""
import numpy as np
import torch
from torch import nn


class Verifier(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('center',torch.zeros(width))
        self.register_buffer('scale',torch.ones(width))
        self.actor=nn.Linear(width,1)
        self.residual=nn.Sequential(nn.Linear(width,24),nn.Tanh(),nn.Linear(24,1))
        self.critic=nn.Sequential(nn.Linear(width,24),nn.Tanh(),nn.Linear(24,1))

    def forward(self,x):
        z=((x-self.center)/self.scale).clamp(-5,5)
        logit=self.actor(z)+self.residual(z)
        return logit.squeeze(-1),self.critic(z).squeeze(-1)


def save(path,model,**meta):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    torch.save(dict(state=model.state_dict(),width=len(model.center),**meta),tmp)
    tmp.replace(path)


def load(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    model=Verifier(obj['width'])
    model.load_state_dict(obj['state'])
    return model.eval()


class Policy:
    def __init__(self,model,draw=None):
        self.model=model
        self.draw=draw

    @torch.no_grad()
    def __call__(self,x):
        logit,value=self.model(torch.from_numpy(x)[None])
        p=float(logit.sigmoid().item())
        if self.draw is None:
            accept=p>=.5
        else:
            p=.05+.90*p
            accept=self.draw.random()<p
        return accept,dict(probability_accept=p,value=float(value.item()))
