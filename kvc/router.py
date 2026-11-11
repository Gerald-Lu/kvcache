"""Router MLP for future attention"""
import torch
import torch.nn as nn


class Router(nn.Module):
    def __init__(self, d_in, d_h, n_out):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.GELU(), nn.Linear(d_h, n_out))

    def forward(self, x):
        return self.net(self.norm(x))

    @staticmethod
    def load(path, device):
        ck = torch.load(path, map_location=device, weights_only=True)
        m = Router(ck["d_in"], ck["hidden"], ck["n_out"]).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        m.layer = ck["layer"]
        return m

    @torch.no_grad()
    def score(self, hidden, rel_pos):
        return self(torch.cat([hidden.float(), rel_pos.float()[:, None]], 1))
