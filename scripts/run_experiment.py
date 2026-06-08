# scripts/run_experiment.py
"""Run the full sweep: 3 perturbation families x 4 strengths x 50 images x 2 probes.
Writes one JSONL record per (probe, family, strength, image)."""
from __future__ import annotations
import json
import random
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from src.model_loader import VLMWithVisionHook, perturbation_paused
from src.data import load_images
from src.perturbations import (
    identity, gaussian_noise, orthogonal_rotation, magnitude_rescale,
    estimate_calibration_norm,
)
from src.probes import (
    build_direct_messages, build_icl_messages, yes_no_probability,
    yes_no_probability_icl_twopass, describe_image_clean,
)


def main() -> None:
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text())
    out_path = Path(cfg["run"]["out_results"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = out_path.open("w")

    print("[1/5] loading images ...")
    images = load_images(
        n=cfg["data"]["n_images"],
        size=tuple(cfg["data"]["image_size"]),
        seed=cfg["data"]["seed"],
        cache_dir=cfg["data"]["cache_dir"],
    )
    assert len(images) == cfg["data"]["n_images"], (len(images), cfg["data"]["n_images"])

    print("[2/5] loading model ...")
    vlm = VLMWithVisionHook(cfg["model"]["name"])
    device = vlm.model.device

    print("[3/5] calibrating activation norm on 8 clean images ...")
    vlm.clear_perturbation()
    calib_norm = estimate_calibration_norm(
        vlm, vlm.processor, [img for _, img in images[:8]], device
    )
    print(f"    mean per-token L2 norm = {calib_norm:.3f}")

    # Probe the visual hidden dim once for the orthogonal-rotation factory.
    print("[4/5] probing vision-token hidden dim ...")
    captured = {}
    def cap(_m, _i, out):
        captured["v"] = out if torch.is_tensor(out) else out[0]
    h = vlm.model.visual.register_forward_hook(cap)
    from qwen_vl_utils import process_vision_info
    msg = [{"role": "user", "content": [
        {"type": "image", "image": images[0][1]},
        {"type": "text", "text": "."},
    ]}]
    txt = vlm.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ii, vi = process_vision_info(msg)
    with torch.no_grad():
        _ = vlm.model(**vlm.processor(text=[txt], images=ii, videos=vi,
                                      padding=True, return_tensors="pt").to(device))
    h.remove()
    hidden = captured["v"].shape[-1]
    dtype = captured["v"].dtype
    print(f"    vision-token hidden dim = {hidden}, dtype = {dtype}")

    # Build the full set of (family, strength_key, perturbation_fn) tuples.
    families = []
    for sig in cfg["perturbations"]["gaussian"]["sigmas"]:
        if sig == 0.0:
            families.append(("gaussian", "0.0", identity()))
        else:
            families.append(("gaussian", str(sig), ("__gaussian__", sig)))
    for s in range(cfg["perturbations"]["rotation"]["n_seeds"]):
        if s == 0:
            families.append(("rotation", "id", identity()))
        else:
            families.append(
                ("rotation", f"seed{s}",
                 orthogonal_rotation(dim=hidden, seed=s, device=device, dtype=dtype)))
    for a in cfg["perturbations"]["rescale"]["alphas"]:
        if a == 1.0:
            families.append(("rescale", "1.0", identity()))
        else:
            families.append(("rescale", str(a), magnitude_rescale(alpha=a)))

    # Build a small bank of ICL fewshots: 2 perturbed + 2 clean images,
    # sampled from the FIRST 8 images so they don't overlap with probe set.
    icl_pool = images[:8]
    eval_set = images[8:]

    # Pre-generate captions for the 8 ICL pool images ONCE on a clean pass.
    # Without this cache, every ICL probe regenerates 4 captions (~3s overhead each).
    print(f"[5/6] caching captions for {len(icl_pool)} ICL-pool images ...")
    icl_pool_captions: dict[str, str] = {}
    with perturbation_paused(vlm):
        for pool_id, pool_img in icl_pool:
            cap = describe_image_clean(vlm, pool_img)
            icl_pool_captions[pool_id] = cap
            print(f"    {pool_id}: {cap[:80]}")

    print(f"[6/6] sweep starts: {len(families)} family-strengths x {len(eval_set)} images x 2 probes")

    def gen_fewshots(family: str, strength_key: str, img_id: str):
        """Return a list of (pool_img_id, label) pairs deterministic in the inputs."""
        seed = hash((family, strength_key, img_id)) & 0xFFFFFFFF
        local_rng = random.Random(seed)
        clean_imgs = local_rng.sample(icl_pool, 2)
        perturbed_imgs = local_rng.sample(
            [x for x in icl_pool if x not in clean_imgs], 2)
        shots = []
        for (p_id, _), (c_id, _) in zip(perturbed_imgs, clean_imgs):
            shots.append((p_id, "yes"))
            shots.append((c_id, "no"))
        return shots

    direct_sys = cfg["probes"]["direct"]["system_prompt"]
    direct_user = cfg["probes"]["direct"]["user_prompt"]
    icl_user = cfg["probes"]["icl"]["user_prompt"]

    t0 = time.time()
    n_done = 0
    for fam, strength_key, fn in families:
        for img_id, img in tqdm(eval_set, desc=f"{fam}:{strength_key}", leave=False):
            # Resolve gaussian sentinels to a per-image deterministic factory.
            if isinstance(fn, tuple) and fn[0] == "__gaussian__":
                _, sig_val = fn
                seed = (int(sig_val * 1000) * 1_000_003) ^ (hash(img_id) & 0xFFFFFFFF)
                resolved_fn = gaussian_noise(sigma=sig_val, calib_norm=calib_norm,
                                             base_seed=seed)
            else:
                resolved_fn = fn

            vlm.set_perturbation(resolved_fn)
            p_direct = yes_no_probability(vlm, build_direct_messages(
                img, direct_sys, direct_user))

            # ICL probe (two-pass): fewshot captions are cached from a CLEAN
            # pass, so the only forward pass here uses the perturbed query.
            fewshot_pairs = gen_fewshots(fam, strength_key, img_id)
            fewshot_descriptors = [
                (label, icl_pool_captions[pool_id])
                for pool_id, label in fewshot_pairs
            ]
            vlm.set_perturbation(resolved_fn)
            p_icl = yes_no_probability_icl_twopass(
                vlm, img, fewshot_descriptors, direct_sys, icl_user)
            vlm.clear_perturbation()

            label = 0 if strength_key in ("0.0", "id", "1.0") else 1
            rec = {
                "img_id": img_id,
                "family": fam,
                "strength_key": strength_key,
                "label": label,
                "p_yes_direct": p_direct,
                "p_yes_icl": p_icl,
            }
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            n_done += 1
    fout.close()
    print(f"done: {n_done} records in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
