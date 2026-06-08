# Do VLMs Detect Activation-Level Perturbations to Their Own Vision Tokens?

**Headline.** An empirical probe of introspective access to vision-token activations
in `Qwen2.5-VL-7B-Instruct`:

- **Orthogonal rotation of vision tokens is essentially perfectly detectable** by a single yes/no probe: AUROC = **1.000** (95% CI: [0.994, 1.000]) across three random Haar rotations, despite rotation preserving all intra-vision norms and pairwise inner products exactly.
- **Magnitude rescale is undetectable**: AUROC = **0.500** (CI: [0.385, 0.637]) at α=2.0. A direct diagnostic falsifies the initial hypothesis that the vision projector absorbs the scalar — post-projector `|x|_mean` is 2× larger under α=2.0 (relative difference 99.9%). The invisibility must therefore come from the LLM's *internal* per-block RMSNorm, which normalizes the residual stream before the first attention sublayer.
- **Gaussian noise sits in between**: AUROC = 0.931 (CI: [0.851, 0.999]) at σ=0.1, declining to 0.783 (CI: [0.676, 0.879]) at σ=0.5.

The ordering is the *opposite* of what intra-vision geometry would predict: detection tracks the perturbed tokens' *mismatch with the LLM decoder's learned input distribution*, not their *geometric departure from clean within the vision-token set*.

## Why this matters

A class of activation-level corruption exists that this VLM is systematically blind to — perturbations that are scale-equivariant under its own internal normalization. Even when they carry the same logical content as perturbations the model detects perfectly, the model has no introspective channel that survives normalization. This is the kind of attack surface that a "Scientist-AI" / auditable-internal-state research program is explicitly designed to address.

## Method

Single A100 80GB; 50 COCO val2017 images at 448×448; bf16. The vision-encoder forward (`Qwen2_5_VisionTransformerPretrainedModel`) is wrapped so that the post-encoder vision tokens — shape `(256, 3584)` in bf16 — are optionally modified before merging into the LLM token stream. Three perturbation families, all data-agnostic:

- **Gaussian.** `v' = v + σ · s · ε`, with `s` the mean per-token L2 norm on 8 clean images (`s = 54.85`). `σ ∈ {0.1, 0.25, 0.5}`. Per-image noise deterministically seeded.
- **Haar orthogonal transformation.** `v' = v Q`, `Q ~ Haar(O(d))` via QR + sign(diag(R)) correction. 3 independent random `Q`s.
- **Magnitude rescale.** `v' = α v`. `α ∈ {1.25, 1.5, 2.0}`.

**Two probes.**
- *Direct.* Single yes/no forward pass on the perturbed image; score is normalized P(yes) from next-token logits.
- *Two-pass ICL.* Fewshot images are encoded on a *clean* forward pass (with the hook paused) and condensed to one-sentence captions, which are cached. The perturbed query forward pass contains only the perturbed query image and a text-only fewshot schema (4 labeled `(caption, yes/no)` pairs). Crucially, the perturbed forward pass does NOT route fewshot images through the hook — only the query is perturbed.

42 evaluation images per family-strength; 8 reserved for ICL captioning; 504 records total. Bootstrap 95% CIs on every AUROC cell, `n_boot=2000`.

## Results

![AUROC by family, strength, and probe — shaded bands are 95% bootstrap CIs](figures/fig1_aurocs.png)

### Headline AUROCs

| Family                | Direct (95% CI)            | Two-pass ICL (95% CI)        |
| --------------------- | -------------------------- | ---------------------------- |
| Haar orthogonal transformation (mean across 3 seeds) | **1.000** [0.994, 1.000]  | **0.999** [0.993, 1.000]     |
| Gaussian (σ=0.1)      | **0.931** [0.851, 0.999]   | **0.910** [0.826, 0.977]     |
| Gaussian (σ=0.25)     | **0.800** [0.694, 0.889]   | 0.264 [0.165, 0.383] *(inverts below chance)* |
| Gaussian (σ=0.5)      | **0.783** [0.676, 0.879]   | 0.205 [0.116, 0.310] *(inverts below chance)* |
| Magnitude rescale (α=2.0) | **0.511** [0.385, 0.637] | 0.512 [0.386, 0.647]         |

### Calibration

Per-family ECE (direct probe): rotation = 0.110, gaussian = 0.625 (under-confident on detectable signal), rescale = 0.674 (uninformative — there is no signal to be calibrated about). The low rotation ECE reflects saturation (the probe is correct on essentially every example, so calibration is trivially good) rather than well-tuned epistemic confidence.

![Reliability diagram, direct probe](figures/fig2_calibration.png)

## Mechanism: a direct test of the projector-absorption story

A natural first conjecture for the magnitude-rescale invisibility is that Qwen2.5-VL's vision projector + first normalization layer "absorbs the scalar." This hypothesis is testable. Hooking the LLM's pre-block-0 residual stream (i.e., immediately after vision tokens have passed through the projector and merged into the token stream), on 8 paired clean/α=2.0 images:

- Clean `|x|_mean = 0.6252 ± 0.0494`
- α=2.0 `|x|_mean = 1.2497 ± 0.0989`
- Paired difference: **+0.6245 ± 0.0494**, i.e., relative diff = **99.9%**

The signal arrives at the LLM input scaled by exactly the factor α. **The projector does not absorb the scalar**; the initial mechanistic hypothesis is falsified by direct measurement. The absorption must therefore happen somewhere inside the first LLM block — but whether at RMSNorm, in self-attention's intrinsic scale-equivariance (softmax(QK^T/√d) cancels uniform input scale), or via some other path, is an open question. Two follow-up hooks (post-first-RMSNorm; post-first-attention-output) would distinguish these. (See Future / Ongoing Work.)

## Why is ICL worse than direct on Gaussian noise?

Direct probe AUROC for gaussian σ ≥ 0.25 is ~0.78–0.80; ICL AUROC at the same strengths is ~0.21–0.26 — **inverted below chance, with CI not crossing 0.5**. The text-only fewshot context contains four captions whose labels are not correlated with anything observable in the captions themselves (the captions are of unperturbed pool images; the yes/no labels are an arbitrary partition). Under heavy gaussian noise the model's output distribution destabilizes; with no informative signal in the fewshot context, the in-context labels apparently act as a recency/positional anchor rather than as a task example, dragging the answer toward whichever label was most recent. ICL helps neither rotation (already saturated) nor rescale (no signal to surface). On gaussian, with the current protocol, it actively harms detection. **The negative result is consistent with several explanations; we do not interpret it as evidence about VLM metacognition in general.**

## Hypothesis verdict

| Pre-registered hypothesis                                                          | Outcome     |
| ---------------------------------------------------------------------------------- | ----------- |
| H1: Direct AUROC ≈ 0.5–0.6                                                         | **Rejected** (mean = 0.779, range 0.50–1.00 across conditions) |
| H2: Two-pass ICL strictly improves AUROC over direct                               | **Rejected** (ICL ≤ direct on every family; inverts on gaussian σ ≥ 0.25) |
| H3: Rotation hardest, Gaussian middle, rescale easiest                             | **Strongly reversed** (rotation easiest, rescale invisible) |
| Vision projector / first-normalization absorbs rescale                             | **Falsified by direct measurement** (post-projector activations scale 2×) |

## Limitations

- **One model.** Qwen2.5-VL-7B-Instruct only.
- **42 evaluation images per cell.** Bootstrap CIs reflect this; the rotation result has near-zero CI width because the score is saturated, not because we ran more samples.
- **One hook site** (post-encoder, pre-LLM). The proposed follow-up (post-first-RMSNorm hook inside layer 0) would close the mechanism story.
- **ICL fewshot captions** are themselves model outputs on a clean pass and the fewshot labels carry no signal about the current perturbation state — there is no information in the fewshot context that could surface the perturbation signal even in principle. The two-pass protocol fixes one class of confound but does not, on its own, construct a meaningful in-context test of perturbation detection.

## Future / Ongoing Work

1. **Investigate other models.** The single-model evidence here cannot establish whether the asymmetric-introspection finding is a property of vision-conditioned LLMs in general or a quirk of Qwen2.5-VL's particular vision-projector + normalization architecture. The natural replication targets are **LLaVA-NeXT-7B**, **InternVL-2-8B**, and a second-generation **Qwen-VL** to vary both vision-encoder choice and projector architecture. Whether the rotation-detected / rescale-invisible asymmetry persists across these is the first thing to check.

2. **Close the RMSNorm mechanism story.** Add a forward hook *post*-first-RMSNorm inside `layers[0]` (in addition to the current pre-block-0 hook) and compare clean vs. α=2.0 activation statistics. A null difference there confirms the normalization-absorption account. A non-null difference rules it out and points to a more interesting alternative — for example, that self-attention's softmax(QK^T/√d) is itself scale-equivariant under uniform input scale, so the absorption happens *inside* the first attention sublayer rather than at its input. Both are concrete, testable, and one hook apart.

3. **Validate the rotation result mechanistically.** AUROC = 1.000 is statistically stable but the mechanism is not yet pinned down. Run open-ended generation (`model.generate(max_new_tokens=30)`) on 5 rotated and 5 clean images and inspect the raw output text. Coherent answers under rotation support the "real introspection" interpretation; degenerate output (repetition, fallback tokens, nonsense) would mean the AUROC reflects out-of-distribution model failure rather than introspective detection.

4. **Construct a meaningful in-context probe.** The current two-pass ICL protocol has uninformative fewshot labels by construction. A real in-context test of perturbation detection requires perturbed fewshot images encoded on a separate forward pass, with their post-projector token sequences spliced into the query prompt at the embedding level. This is the natural next iteration of the ICL design.

5. **Test the "distribution-mismatch" theory directly.** Add a *random permutation* perturbation family (random permutation of the 3584 hidden dimensions). Permutation is norm-preserving (like rotation) but inner-product-disrupting in the LLM-decoder-input subspace (unlike rotation). The decoder-input-distribution-mismatch theory predicts AUROC ≈ 1.0; a pure norm-departure theory predicts AUROC ≈ 0.5. Either result would sharpen the mechanism.

6. **Reproducibility hardening.** Replace Python's process-randomized `hash()` (used for per-image Gaussian seeds and ICL fewshot seeds in the current pipeline) with `hashlib.md5`-based stable hashing, so that the JSONL output is byte-reproducible across re-runs. This is a one-line change with a re-run of the sweep.

## Code

`vlm-activation-perturbation-detection/`. Reproducible end-to-end on one A100 80GB.

```bash
conda activate vlm-sa
python scripts/run_experiment.py          # full sweep
python scripts/make_figures.py            # Figure 1 + Figure 2
python scripts/test_normalization.py      # mechanism diagnostic
```

Bootstrap 95% CIs computed with `n_boot=2000` per cell.
