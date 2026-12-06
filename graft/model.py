from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn


class GRAFT(nn.Module):
    def __init__(self, genes: int = 976, seed: int = 52) -> None:
        super().__init__()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.identity = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 32), nn.Tanh())
        self.ref = nn.Sequential(nn.Linear(genes, 16), nn.Tanh())
        self.diff = nn.Linear(genes, 16, bias=False)
        # Advance the RNG to match the published initialization.
        nn.Linear(48 * 16, 32, bias=False)
        self.query = nn.Sequential(nn.Linear(256 + genes, 64), nn.GELU(), nn.LayerNorm(64))
        self.hyper = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 128))
        self.post = nn.Sequential(nn.LayerNorm(64), nn.GELU())
        self.output = nn.Linear(64, genes, bias=False)
        nn.init.normal_(self.output.weight, std=0.01)
        self.skip = nn.Linear(32, 32, bias=False)
        self.mlp = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
        nn.init.eye_(self.skip.weight)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.token_embed = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 32, bias=False))
        self.transformer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )

    def summarize(self, p: Mapping[str, Tensor]) -> Tensor:
        fixed = torch.cat((self.identity(p["x"]), self.ref(p["mean"])), dim=-1)
        fixed = fixed - fixed.mean(0)
        fixed = fixed / fixed.square().mean(0).clamp_min(0.05**2).sqrt()
        residual = torch.tanh(self.diff(p["delta"] - p["delta"].mean(0)))
        residual = residual - residual.mean(0)
        residual = residual / residual.square().mean(0).clamp_min(0.05**2).sqrt()
        observed = torch.cat((fixed, residual), dim=-1)
        reference = torch.cat((fixed, torch.zeros_like(residual)), dim=-1)
        pooled = self.transformer(self.token_embed(torch.stack((observed, reference)))).mean(dim=1)
        difference = pooled[0] - pooled[1]
        return difference / difference.square().mean().add(1e-8).sqrt().clamp_min(1.0)

    def encode(self, support: Mapping[str, Mapping[str, Tensor]]) -> dict[str, Tensor]:
        assay = support.get("genetic")
        raw = self.summarize(assay) if assay is not None and len(assay["x"]) else self.output.weight.new_zeros(32)
        zero = torch.zeros_like(raw)
        return {"raw": raw, "z": self.skip(raw) + self.mlp(raw) - (self.skip(zero) + self.mlp(zero))}

    def decode_with_features(
        self, query: Mapping[str, Tensor], state: Mapping[str, Tensor]
    ) -> tuple[Tensor, Tensor]:
        features = self.query(torch.cat((query["x"], query["mean"]), dim=-1))
        film = self.hyper(state["z"]) - self.hyper(torch.zeros_like(state["z"]))
        gamma, beta = film.chunk(2, dim=-1)
        conditional = self.post(features * (1 + 0.5 * gamma.tanh()) + beta)
        prediction = query["mean"] + self.output(conditional - self.post(features))
        return prediction, conditional

    def decode(self, query: Mapping[str, Tensor], state: Mapping[str, Tensor]) -> Tensor:
        return self.decode_with_features(query, state)[0]

    def forward(
        self, query: Mapping[str, Tensor], state: Mapping[str, Tensor]
    ) -> Tensor:
        return self.decode(query, state)
