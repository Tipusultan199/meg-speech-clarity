"""Checked layer pooling for the exact releases pinned in inputs/checkpoints.json."""

import sys
from contextlib import contextmanager

import numpy as np
import torch

from study import HERE, SEED, SIZES, check

sys.path.insert(0, str(HERE / "vendor"))
import universal_brain as ubm
from neuraltrain.models import brainomni
from neuraltrain.models.brainomni import NtBrainOmni
from neuraltrain.pretrain.encoder import load_encoder as encoder_from_config

DIMS = {
    "xtiny": (6, 128),
    "tiny": (12, 192),
    "small": (12, 384),
    "base": (12, 768),
    "random": (12, 768),
    "omni": (1, 512),
}


@contextmanager
def omni_ieee(device_type):
    """PyTorch 2.10 can shadow the cuDNN precision object with its namesake rnn module."""
    cudnn = torch.backends.cudnn
    handles = (cudnn.conv, type(cudnn).rnn, torch.backends.cuda.matmul)
    old = [h.fp32_precision for h in handles]
    try:
        for h in handles:
            h.fp32_precision = "ieee"
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        for h, value in zip(handles, old):
            h.fp32_precision = value


def load_models(folder, device, nch=157):
    # The adapter is local to this worker. Preserve all three precision flags.
    if str(device).startswith("cuda") and torch.__version__.split("+")[0] == "2.10.0":
        brainomni.full_fp32 = omni_ieee
        print("BrainOmni IEEE FP32 guard for PyTorch 2.10.0", flush=True)
    models = {}
    for s in (*SIZES, "random", "omni"):
        if s == "omni":
            m = NtBrainOmni(from_pretrained_name=str(folder / "omni")).build(nch, 2048)
        elif s == "random":
            m = encoder_from_config(
                folder / "base", device="meg", load_weights=False, random_init_seed=SEED
            )
        else:
            m = ubm.load_encoder(folder / s, device="meg", progress=False)
        models[s] = m.eval().requires_grad_(False).to(device)
    return models


@torch.inference_mode()
def layer_pool(model, signal, positions):
    """Preserve batch boundaries in Titan's packed sequence, dropping appended registers."""
    batch, channels, t = signal.shape
    check(t == 1600 and positions.shape == (batch, channels, 8), "UBM axis contract")
    nt = channels * 16
    enc = model.model.encoder
    nr = model.model.config.n_register_tokens
    pooled = []

    def capture(mod, args, z):
        check(
            z.ndim == 3 and z.shape[:2] == (1, batch * (nt + nr)),
            f"Unexpected packed shape {z.shape}",
        )
        a = z.reshape(batch, nt + nr, -1)[:, :nt]
        pooled.append(enc.norm(a).float().mean(1))

    hooks = [layer.register_forward_hook(capture) for layer in enc.layers.values()]
    try:
        output = model(x=signal, channel_positions=positions)
    finally:
        for h in hooks:
            h.remove()
    check(
        output.shape[:2] == (batch, nt) and len(pooled) == len(enc.layers),
        "token count",
    )
    torch.testing.assert_close(pooled[-1], output.float().mean(1), atol=2e-5, rtol=2e-4)
    return torch.stack(pooled, 1)


@torch.inference_mode()
def embed(models, ubm_data, omni_data, mni, scanner, device):
    check(ubm_data.ndim == 2 and ubm_data.shape[1] == 3200, "16 s at 200 Hz")
    channels = len(ubm_data)
    check(omni_data.shape == (channels, 4096), "16 s at 256 Hz")

    def as_t(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    def windows(x):
        return as_t(x.reshape(channels, 2, -1).transpose(1, 0, 2))

    def pos(x):
        return as_t(np.stack([x, x]))

    out = {}
    for name, model in models.items():
        if name == "omni":
            raw = model(windows(omni_data), pos(scanner))
            check(
                raw.shape == (2, 16, 40, 512), f"BrainOmni unexpected shape {raw.shape}"
            )
            z = raw.float().mean((1, 2)).unsqueeze(1)
        else:
            z = layer_pool(model, windows(ubm_data), pos(mni))
        check(
            z.shape == (2, *DIMS[name]) and torch.isfinite(z).all().item(),
            f"bad encoder {name}",
        )
        out[name] = z.mean(0).cpu().numpy()
    check(
        not np.allclose(out["base"], out["random"]),
        "random initialization matched trained weights",
    )
    return out
