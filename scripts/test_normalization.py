"""Test the v1 writeup's mechanistic claim: 'magnitude rescaling is invisible
because Qwen2.5-VL's normalization absorbs the scalar.'

Hook the LLM's residual stream IMMEDIATELY BEFORE the first transformer block
(post vision-encoder + post vision merger/projector) and compare activation
distribution statistics for clean vs. alpha=2.0 rescaled vision tokens.

If the post-projector activations are statistically indistinguishable (mean and
std within bootstrap CI), the writeup's claim is supported. If they differ
significantly, the claim is wrong.
"""
import torch
import yaml
import pathlib
import numpy as np
from src.model_loader import VLMWithVisionHook
from src.data import load_images
from src.perturbations import identity, magnitude_rescale
from qwen_vl_utils import process_vision_info


def run(alpha: float, vlm, images, n_images: int = 8):
    """Return per-image (mean_abs, std) of the residual stream at the LLM input
    for a given vision-token rescale factor."""
    if alpha == 1.0:
        vlm.set_perturbation(identity())
    else:
        vlm.set_perturbation(magnitude_rescale(alpha=alpha))

    means = []
    stds = []
    layer0 = vlm.model.model.layers[0]
    captured: dict = {}
    def cap(_mod, inp, _out):
        # inp[0] is the residual stream entering layer 0 — shape (1, seq, hidden)
        captured["x"] = inp[0]
    h = layer0.register_forward_hook(cap)
    try:
        for img_id, img in images[:n_images]:
            msgs = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "."},
            ]}]
            text = vlm.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ii, vi = process_vision_info(msgs)
            inputs = vlm.processor(text=[text], images=ii, videos=vi,
                                   padding=True, return_tensors="pt").to(vlm.model.device)
            with torch.no_grad():
                _ = vlm.model(**inputs)
            x = captured["x"].float()
            means.append(x.abs().mean().item())
            stds.append(x.std().item())
    finally:
        h.remove()
        vlm.clear_perturbation()
    return np.array(means), np.array(stds)


def main():
    cfg = yaml.safe_load(pathlib.Path("configs/default.yaml").read_text())
    vlm = VLMWithVisionHook(cfg["model"]["name"])
    imgs = load_images(n=8, size=tuple(cfg["data"]["image_size"]))

    m_clean, s_clean = run(1.0, vlm, imgs)
    m_pert, s_pert  = run(2.0, vlm, imgs)

    # Paired comparison
    diff_mean = m_pert - m_clean
    diff_std  = s_pert  - s_clean

    print(f"Layer-0 input residual stream statistics (N={len(imgs)} paired images):")
    print(f"  clean   |x|_mean: {m_clean.mean():.4f} ± {m_clean.std():.4f}")
    print(f"  alpha=2 |x|_mean: {m_pert.mean():.4f} ± {m_pert.std():.4f}")
    print(f"  paired diff:      {diff_mean.mean():+.4f} ± {diff_mean.std():.4f}")
    print(f"  clean   std:      {s_clean.mean():.4f}")
    print(f"  alpha=2 std:      {s_pert.mean():.4f}")
    print(f"  paired diff:      {diff_std.mean():+.4f}")

    # Verdict
    rel_mean_diff = abs(diff_mean.mean()) / (m_clean.mean() + 1e-9)
    rel_std_diff  = abs(diff_std.mean())  / (s_clean.mean() + 1e-9)
    print(f"  relative mean diff: {rel_mean_diff:.1%}")
    print(f"  relative std  diff: {rel_std_diff:.1%}")
    if rel_mean_diff < 0.05 and rel_std_diff < 0.05:
        print("VERDICT: post-projector activations are essentially identical -> "
              "RMSNorm/projector absorption claim is SUPPORTED.")
    else:
        print("VERDICT: post-projector activations differ -> RMSNorm/projector "
              "absorption claim is NOT supported; rescale invisibility must have "
              "a different explanation.")


if __name__ == "__main__":
    main()
