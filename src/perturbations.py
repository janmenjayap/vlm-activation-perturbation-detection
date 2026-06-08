"""Three a-semantic perturbations on vision-token activations.

Each factory returns a function ``fn(v: Tensor) -> Tensor`` that the model wrapper
calls on the vision-encoder output. All three are *data-agnostic*: their parameters
do not depend on the image content.
"""
from __future__ import annotations
from typing import Callable
import torch

PerturbationFn = Callable[[torch.Tensor], torch.Tensor]


def identity() -> PerturbationFn:
    return lambda v: v


def gaussian_noise(sigma: float, calib_norm: float, base_seed: int) -> PerturbationFn:
    """v' = v + sigma * calib_norm * eps,  eps ~ N(0, I).

    Noise is re-seeded per call from ``base_seed`` so the output is exactly
    deterministic given (sigma, base_seed). Use a fresh ``base_seed`` per
    (sigma, image_id) when calling the factory from the experiment loop.
    """
    def fn(v: torch.Tensor) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(base_seed)
        eps = torch.randn(v.shape, generator=gen, dtype=torch.float32).to(
            device=v.device, dtype=v.dtype
        )
        return v + sigma * calib_norm * eps
    return fn


def orthogonal_rotation(dim: int, seed: int, device, dtype) -> PerturbationFn:
    """v' = v @ Q,  Q sampled from Haar measure on O(dim).

    Uses the standard "QR on Gaussian + sign of diag(R)" recipe so the result is
    actually Haar-distributed (a bare det-flip is not measure-preserving).
    Preserves L2 norms and pairwise inner products.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R))
    Q = Q.to(device=device, dtype=dtype)
    def fn(v: torch.Tensor) -> torch.Tensor:
        return v @ Q
    return fn


def magnitude_rescale(alpha: float) -> PerturbationFn:
    """v' = alpha * v.  Trivially a-semantic, easy detection baseline."""
    def fn(v: torch.Tensor) -> torch.Tensor:
        return v * alpha
    return fn


@torch.no_grad()
def estimate_calibration_norm(vlm, processor, sample_images, device) -> float:
    """Return the mean per-token L2 norm of vision tokens on a small clean batch."""
    from qwen_vl_utils import process_vision_info
    norms = []
    for img in sample_images:
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": "."},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                           padding=True, return_tensors="pt").to(device)
        captured = {}
        def cap(_m, _i, out):
            captured["v"] = out if torch.is_tensor(out) else out[0]
        h = vlm.model.visual.register_forward_hook(cap)
        try:
            _ = vlm.model(**inputs)
        finally:
            h.remove()
        v = captured["v"].float()
        norms.append(v.norm(dim=-1).mean().item())
    return float(sum(norms) / len(norms))
