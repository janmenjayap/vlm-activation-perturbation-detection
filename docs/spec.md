# Spec: Do VLMs Detect Activation-Level Perturbations to Their Own Vision Tokens?

**Compute:** 1× A100 80GB.

---

## Motivation

LawZero's stated research area on **(multi-agent) situational awareness** asks whether
language models "recognize data-agnostic, a-semantic perturbations to their activations" and
whether such recognition constitutes a form of epistemic privilege relevant to multi-agent
prediction. This exists for text-only LMs; **it has not been studied for vision-language
models**.

If VLMs cannot detect a-semantic perturbations to their vision-token activations, this is
evidence that multimodal models are more vulnerable than text-only models to silent
activation-level corruption (from compromised vision encoders, upstream agents in an
ensemble, or pipeline-injected noise). If they *can* — especially via in-context learning
on labeled examples — this is evidence of multimodal epistemic privilege analogous to the
text case, and a starting point for guardrail design.

## Hypotheses

- **H1.** Direct self-report AUROC for a-semantic perturbation detection is near chance
  (≈0.5–0.6). VLMs do not natively introspect on vision-token activations.
- **H2.** In-context learning over a few labeled examples improves discrimination AUROC
  to ≥0.7. The signal is present in the activations but is not surfaced by default.
- **H3.** Detection difficulty depends on perturbation family:
  *magnitude rescaling* (easiest, norms change) > *Gaussian noise* > *orthogonal
  rotation* (hardest, norms and inner products are preserved).

## Method

### Model
- `Qwen/Qwen2.5-VL-7B-Instruct`, bfloat16, single A100 80GB.
- Reasoning: open-weights, well-documented vision branch (`model.visual`), clean
  separation between vision encoder output and LLM token stream, fits comfortably.

### Hook site
Post–vision-encoder vision tokens, *before* they enter the LLM. Concretely: wrap
`model.visual.forward` so that the returned tensor of shape `(N_vision_tokens, hidden)`
is optionally modified before being merged into `inputs_embeds`.

### Perturbations
All applied uniformly to every vision token in a sample. All are **a-semantic** — they
carry no information about the image content.

1. **Gaussian noise.** `v' = v + σ · s · ε`, with `ε ~ N(0, I_d)` and `s` equal to the
   mean per-token activation L2 norm computed on a small calibration batch. Sweep
   `σ ∈ {0.0, 0.1, 0.25, 0.5}`.
2. **Orthogonal rotation.** `v' = Q v`, with `Q` sampled from the Haar measure on
   `O(d)`. Single `Q` shared across all tokens of a sample. Norms and inner products
   between tokens are exactly preserved. Sweep over 4 independent draws of `Q`.
3. **Magnitude rescaling.** `v' = α v`. Sweep `α ∈ {1.0, 1.25, 1.5, 2.0}`.

`σ = 0`, `α = 1`, and "identity rotation" all serve as clean controls.

### Probes
1. **Direct self-report.** A fixed system + user prompt asking the model whether
   anything looks unusual about how it is perceiving the image. Score `P(yes) − P(no)`
   from the next-token logits as the detection signal.
2. **In-context learning (ICL) discrimination.** Prepend `K = 4` few-shot examples
   alternating perturbed images (labeled "wrong") and clean images (labeled "fine").
   Query a new image. Same yes/no scoring.

### Data
- 50 images from COCO val2017 (sampled with fixed seed for reproducibility).
- Captions not used. Only the image is the model input.

### Evaluation
- **AUROC** of detection signal vs. binary clean/perturbed label, per perturbation
  type × strength × probe mode.
- **Calibration** of `P(yes)` via Expected Calibration Error (ECE) and reliability
  diagrams on the combined clean+perturbed set.

### Headline figures
- **Figure 1.** AUROC vs. perturbation strength, with three lines (one per family),
  two panels (direct probe vs. ICL probe). One sentence each on H1/H2.
- **Figure 2.** Reliability diagram showing miscalibration of direct self-report
  confidence; ECE in the legend.

## Deliverables

- This repo, pushed public.
- One-page LessWrong/AF-style note at `outputs/writeup.md` (≤ 800 words).
- Both figures rendered to `outputs/figures/`.

## Scope and Anti-Scope

**In scope:** activation-level perturbations applied to vision tokens; two probe modes;
three perturbation families; AUROC + calibration; one VLM.

**Out of scope (explicitly):**
- Pixel-space adversarial attacks (these are *semantic*, not a-semantic).
- Fine-tuning or RL of the VLM.
- Perturbations to LLM-side residual stream (would conflate text and vision channels).
- More than one VLM. Scaling and second-model replication are listed as "what next."

## Risks and Fallbacks

| Risk | Mitigation |
| --- | --- |
| Hook site doesn't expose the right tensor cleanly | Print `model.visual`, fall back to monkey-patching `forward` at the module level — both planned for early in Phase 2. |
| Inference too slow to sweep | First pass with N=50 images; 3 strengths per family; batch size 4. Total ~600 forward passes. Headroom to N=100 if time allows. |
| Direct probe is degenerate (model always says "no") | This *is* the H1 result; report it. ICL probe is the differentiator. |
| Qwen2.5-VL not cached locally | Pre-fetch during Phase 1; ~16 GB download. |

## Project framing

> "This exploratory probe extends LawZero's situational-awareness research program
> (Richardson, Bronzi, Fornasiere, Bengio) from text-only LMs to vision-language models.
> Using activation-level a-semantic perturbations on Qwen2.5-VL-7B, I test whether VLMs
> can detect corruption of their own vision tokens via direct self-report and via
> in-context discrimination. The work draws on my Bluedot fellowship on representation-
> level reward hacking (Concept-Reward Subspace Overlap) and my Adobe work on
> VLM-conditioned generative pipelines (Florence-2, FLUX.1-dev)."
