# Open Items / Next Iteration

These are the open items from the v2 independent code review (June 8 2026). Listed in priority order; items 1 and 2 alone close the two highest-impact reviewer objections in <45 minutes total.

## P0 — must fix before submitting

### 1. Reproducibility: replace `hash()` with `hashlib.md5`
- **What:** Python's built-in `hash()` for strings/tuples is randomized per process when `PYTHONHASHSEED` is unset (default). The v2 sweep used `hash()` for Gaussian noise seeding (`scripts/run_experiment.py:134`) and ICL fewshot seeding (`scripts/run_experiment.py:112`). The `main.jsonl` is therefore NOT reproducible from the code alone.
- **Fix:** Use `hashlib.md5(key.encode()).digest()[:4]` (or `int.from_bytes(...)`) at both sites.
- **Cost:** ~30 sec of code + 5–10 min to re-run the sweep + 1 min to re-make figures.
- **Why it matters:** The writeup says "All seeds fixed." That claim is currently false.

### 2. Validate the rotation AUROC = 1.0 mechanism
- **What:** Open-ended generation (`model.generate(max_new_tokens=30)`) on 5 rotated and 5 clean images. Log the raw outputs.
- **Result interpretation:**
  - If rotated generations are coherent answers (e.g., "Yes, the colors look strange") → introspection is real, headline survives.
  - If rotated generations are degenerate (repetition, gibberish, "yes yes yes…") → the rotation AUROC is "model is confused; yes is the fallback token", not introspection. Headline needs caveat.
- **Cost:** ~30 min.
- **Why it matters:** The current writeup builds interpretive weight ("introspectively blind/aware") on top of a number whose mechanism is unverified. One v1 reviewer flagged this; v2 didn't address it.

### 3. Tighten writeup wording
- Drop "well-calibrated" for rotation (ECE = 0.110 is calibration-by-saturation; meaningless when AUROC = 1.000).
- Soften "demonstrably introspectively blind" → "introspectively blind on Qwen2.5-VL under these perturbations."
- Reframe the ICL Gaussian inversion (AUROC = 0.21) from "meaningful negative result" → "uninterpretable under the current protocol; see Limitations." The two-pass labels are arbitrary w.r.t. the captions, so the inversion may be a recency-heuristic artifact, not introspection.
- Replace "orthogonal rotation" with "Haar orthogonal transformation" in headline/title (Haar on O(d) includes reflections; not SO(d)).
- **Cost:** 15 min.

## P1 — pushes toward strong accept

### 4. Hook *post*-first-RMSNorm in `test_normalization.py`
- **What:** The current diagnostic hooks pre-block-0 (which only proves the signal arrives at the LLM intact). To actually test the "internal RMSNorm absorbs the scale" claim, add a second hook inside `layers[0]` immediately after the first RMSNorm sublayer.
- **Bonus:** Also check whether self-attention output is invariant under uniform input scale (it should be — QK softmax is scale-equivariant). This distinguishes "RMSNorm did it" from "attention is scale-equivariant by construction." Both are plausible; only one is currently asserted.
- **Cost:** ~30 min.
- **Why it matters:** Without this, the v2 mechanistic claim is the same kind of post-hoc rationalization the v1 reviewer flagged, just one level deeper.

### 5. Properly perturb ICL fewshots (real two-pass ICL)
- **What:** The v2 two-pass protocol uses *clean* captions of unperturbed pool images, labeled randomly with yes/no. The labels are uncorrelated with anything observable in the fewshot context. So the "ICL inverts" finding can't be about ICL — there's no signal to surface even in principle.
- **Fix options:**
  - Best: encode 2 perturbed + 2 clean pool images on separate forward passes, cache the vision-token sequences post-projector, splice them into the perturbed query prompt at the embedding level. Complex.
  - Easier alternative the reviewer suggested: add a `permutation` perturbation family (random permutation of the 3584 hidden dimensions). It's norm-preserving but out-of-distribution. If AUROC ≈ 1.0 the "decoder-input distribution-mismatch" theory survives a falsification test; if AUROC ≈ 0.5 the theory needs revision.
- **Cost:** 45 min for the permutation family; ≥2 h for true embedding-level fewshot injection.

### 6. Bump `describe_image_clean(max_new_tokens=24)` to 64
- **What:** Some pool captions get truncated mid-word (e.g., `"...refrigerator wi"`), placing malformed English into the ICL prompt.
- **Cost:** 1 line + rerun the sweep.

### 7. Caption-pool scaling check
- **What:** All 504 ICL probes draw from a pool of 8 captions, so bootstrap CIs on ICL overclaim effective N. Double the pool to 16 (use images 8–24 as pool, images 24–66 as eval) and compare ICL AUROCs.
- **Cost:** 20 min code + rerun.

## P2 — nice to have

### 8. Replicate on LLaVA-NeXT-7B
- **What:** Validates the multimodal-not-just-Qwen scope.
- **Cost:** ~60 min (rerun the full sweep on a second model).

### 9. Replace model-generated fewshot captions with ground-truth COCO captions
- Avoids the small caption-fidelity confound and gives the ICL prompt a guaranteed-correct text anchor.
- **Cost:** ~30 min once the COCO annotation file is on disk.

## Order of execution if you have one more sprint

If you only have 45 minutes: 1 → 2 → 3.
If you have ~2 hours: 1 → 2 → 3 → 4 → 5 (permutation family).
If you have ~4 hours: add 8.

## What I learned from the v1 → v2 → v2-review cycle

- Fixing a confound by *substituting* a structurally similar confound is easy; check the *information content* of the new protocol, not just its surface validity. (The two-pass ICL "fix" preserved the v1 problem — labels still uninformative — in a more disguised form.)
- "Set the seed" claims need a stable hash function across processes. Python's `hash()` is randomized; `hashlib` is not.
- A diagnostic that measures *one operation before* the mechanism you want to test does not test the mechanism; it constrains a different one.
- The most important sign of a good researcher is willingness to falsify their own claim with a direct measurement. The RMSNorm test (which falsified the v1 absorption claim) was the single best thing in v2. Keep doing this.
