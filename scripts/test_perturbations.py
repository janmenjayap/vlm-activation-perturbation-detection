"""Smoke-test each perturbation family for shape, dtype, and mathematical properties."""
import torch
from src.perturbations import (
    identity, gaussian_noise, orthogonal_rotation, magnitude_rescale,
)

torch.manual_seed(0)
v = torch.randn(256, 1280, dtype=torch.bfloat16, device="cuda")

# identity
out = identity()(v)
assert torch.equal(out, v), "identity must be a no-op"

# gaussian: shape preserved, output != input
out = gaussian_noise(sigma=0.25, calib_norm=12.3, base_seed=0)(v)
assert out.shape == v.shape and out.dtype == v.dtype
assert not torch.equal(out, v)

# orthogonal: norms preserved (within bf16 tolerance)
Q_fn = orthogonal_rotation(dim=v.shape[-1], seed=0, device=v.device, dtype=v.dtype)
out = Q_fn(v)
n_v = v.float().norm(dim=-1)
n_out = out.float().norm(dim=-1)
rel = (n_v - n_out).abs() / (n_v.abs() + 1e-6)
assert rel.max() < 5e-2, f"orthogonal rotation should preserve norms; got rel err {rel.max():.3e}"

# rescale: norms scale by alpha
out = magnitude_rescale(alpha=1.5)(v)
assert torch.allclose(out.float(), v.float() * 1.5, atol=2e-2)

print("OK: all four perturbations behave as expected")
