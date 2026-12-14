"""Matched scratch learners. Fixed seeds are averaged before scoring."""

import numpy as np
import torch
from torch import nn

from learn import offsets
from study import SEED


class SharedEncoder(nn.Module):
    def __init__(self, c, arch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c, 48, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv1d(48, 48, 11, 5, 5, groups=48),
            nn.Conv1d(48, 48, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.AvgPool1d(4),
        )
        if arch == "transformer":
            self.pos = nn.Parameter(torch.randn(1, 40, 48) * 0.02)
            self.head = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    48, 4, 96, 0.2, batch_first=True, activation="gelu"
                ),
                2,
            )
        else:
            self.pos = None
            self.head = nn.Sequential(
                nn.Conv1d(48, 48, 5, padding=2),
                nn.GroupNorm(6, 48),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Conv1d(48, 48, 5, padding=2),
                nn.GELU(),
            )
        self.mlp = nn.Sequential(
            nn.Linear(144, 48), nn.GELU(), nn.Dropout(0.25), nn.Linear(48, 1)
        )

    def forward(self, x):
        n, r, c, t = x.shape
        z = self.conv(x.reshape(n * r, c, t))
        if self.pos is not None:
            z = self.head(z.transpose(1, 2) + self.pos).mean(1)
        else:
            z = self.head(z).mean(2)
        a, b = z.reshape(n, 2, -1).unbind(1)
        return self.mlp(torch.cat([a, b, b - a], 1)).squeeze(-1)


def fit(arch, f, x, tr, te, device, seed, epochs, tune):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = SharedEncoder(x.shape[2], arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    train = f.iloc[tr]
    y = train.gain.to_numpy(float)
    offset = offsets(train, f[["group"]], y)
    target = torch.tensor(y - offset[tr], device=device, dtype=torch.float32)
    rng = np.random.default_rng(seed)

    def fetch(ids):
        return torch.as_tensor(x[ids], dtype=torch.float32, device=device)

    best = float("inf")
    chosen = epochs
    hist = []
    for e in range(1, epochs + 1):
        model.train()
        for i in range(0, len(tr), 32):
            if i == 0:
                order = rng.permutation(len(tr))
            b = order[i : i + 32]
            opt.zero_grad(set_to_none=True)
            pred = model(fetch(tr[b]))
            loss = nn.functional.smooth_l1_loss(pred, target[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if tune or e == epochs:
            model.eval()
            with torch.inference_mode():
                p = (
                    torch.cat(
                        [model(fetch(te[i : i + 32])) for i in range(0, len(te), 32)]
                    )
                    .cpu()
                    .numpy()
                )
            p = (p + offset[te]).clip(-5, 5)
            if tune:
                use = f.iloc[te].group.to_numpy() == "main"
                score = abs(p[use] - f.iloc[te].gain.to_numpy()[use]).mean()
                hist.append(float(score))
                if score < best:
                    best = score
                    chosen = e
    return p, chosen, hist, sum(p.numel() for p in model.parameters())


def deep(f, x, tr, te, itr, iva, device, seeds=(SEED, SEED + 1, SEED + 2), epochs=18):
    out = {}
    log = {}
    for arch in ("cnn", "transformer"):
        ps = []
        for seed in seeds:
            _, n, hist, count = fit(arch, f, x, itr, iva, device, seed, epochs, True)
            p, _, _, _ = fit(arch, f, x, tr, te, device, seed, n, False)
            ps.append(p)
            out[f"{arch}_seed_{seed}"] = p
            log[f"{arch}_{seed}"] = dict(
                epochs=n, validation_mae=hist, parameters=count
            )
        out[arch] = np.mean(ps, axis=0)
    return out, log
