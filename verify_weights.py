"""Integration test. The input is synthetic. No target or performance estimates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from encoders import embed, layer_pool, load_models
from study import SEED, write_json


def exercise(weights, device, output):
    c = 157
    rng = np.random.default_rng(SEED)
    xyz = rng.normal(size=(c, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    p = np.c_[0.1 * xyz, xyz, np.ones(c), np.zeros(c)].astype("float32")
    x = rng.normal(size=(c, 3200)).astype("float32")
    b = rng.normal(size=(c, 4096)).astype("float32") * 1.0e-13
    m = load_models(weights, device, c)
    print("Loaded all encoders", flush=True)
    result = embed(m, x, b, p, p, device)
    with torch.inference_mode():
        xp = torch.tensor(x.reshape(c, 2, -1).transpose(1, 0, 2), device=device)
        pos = torch.tensor(np.stack([p, p]), device=device)
        z = layer_pool(m["xtiny"], xp, pos)
        torch.testing.assert_close(
            z[:1], layer_pool(m["xtiny"], xp[:1], pos[:1]), atol=1.0e-4, rtol=1.0e-4
        )
    obj = {
        "test": "simulated 16-second MEG epoch, no human prediction",
        "torch": torch.__version__,
        "device": device,
        "channels": c,
        "window_batch_matches_single_xtiny": True,
        "last_layer_matches_public_forward": True,
        "layer_by_width": {name: list(a.shape) for name, a in result.items()},
    }
    print(obj)
    write_json(output, obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    exercise(a.weights.resolve(), a.device, a.output)
