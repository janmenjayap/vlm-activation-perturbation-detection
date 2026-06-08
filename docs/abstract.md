# Abstract

**Title.** Do VLMs Detect Activation-Level Perturbations to Their Own Vision Tokens?

**One-line insight.** A VLM's yes/no output separability for vision-token corruption is asymmetric — perfect for transformations that disrupt the alignment with the LLM decoder's learned input distribution (rotation), absent for transformations that are scale-equivariant under operations inside the first LLM block (uniform rescale).

## What this work does

We hook the vision-encoder output of `Qwen2.5-VL-7B-Instruct` and inject three families of **a-semantic** (data-agnostic) perturbations to its vision tokens: (i) Gaussian noise calibrated to the per-token activation norm, (ii) random Haar orthogonal transformations of the token embedding space, (iii) uniform magnitude rescale. We then probe whether the model detects these corruptions via two protocols: a direct yes/no self-report and a two-pass in-context probe with clean-pass-cached fewshot captions. Detection is scored from next-token logits over the yes/no vocabulary. AUROC is computed per (family, strength) cell over 42 evaluation images with 2000-sample bootstrap 95% confidence intervals.

We then directly test the candidate mechanism: hook the LLM's pre-block-0 residual stream and compare clean vs. α=2.0 rescaled activation distributions.

## Headline finding

| Family | Direct AUROC (95% CI) | Mechanism |
| --- | --- | --- |
| Haar orthogonal transformation | **1.000** [0.994, 1.000] | breaks alignment between vision-token subspace and the LLM decoder's learned input distribution |
| Gaussian noise (σ=0.1) | 0.931 [0.851, 0.999] | partial alignment break; detectability decreases with σ as the model's output distribution destabilizes |
| Magnitude rescale (α=2.0) | **0.500** [0.385, 0.637] | signal arrives intact at LLM input (post-projector \|x\|_mean scales by α exactly) but is absorbed somewhere inside the first LLM block; whether at RMSNorm, in attention's intrinsic scale-equivariance, or elsewhere is open |

The ordering inverts what intra-vision geometry predicts. Rotation preserves all intra-vision norms and inner products exactly — but is the *easiest* perturbation to detect. Rescale changes intra-vision magnitudes by a large factor — but is the *only* perturbation the model is blind to. The absorption is not at the vision encoder or its projector (we tested this directly and falsified our initial guess); it happens somewhere inside the LLM's first transformer block, but the exact operation is an open question (RMSNorm vs. attention's intrinsic scale-equivariance vs. another path).

## Why this matters

There is a broader research program asking whether language models recognize "data-agnostic, a-semantic perturbations to their activations" and whether such recognition reflects epistemic privilege over their own internal state. The text-only case has received most of the attention so far. This work is a first multimodal probe of the same question, and produces a specific, useful negative: there is a class of vision-token corruption — scale-equivariant under operations inside the model's first LLM block — that this model's yes/no output is *systematically* unable to distinguish from clean, even though its output perfectly separates adjacent perturbation classes. This is the kind of attack surface that an auditable-internal-state research program would need to make visible.

## Related work

### LLM introspection and latent-knowledge probing
- **Burns et al. (2022)** *Discovering Latent Knowledge in Language Models Without Supervision* (CCS): probes latent representations for truth/falsity contrasts. Establishes that latent knowledge can be present even when not surfaced by direct prompting — closely analogous to our finding that the model's logits carry strong perturbation signal even when its expressed yes/no answer is under-confident.
- **Lindsey et al.** (Anthropic) on **introspective capabilities** in LLMs: directly injects activation perturbations and asks the model about them. The closest single piece of prior work to ours; we run the multimodal analogue.
- **Templeton et al. (2024)** *Scaling Monosemanticity*: feature-level interpretability via sparse coding. Different toolkit (no perturbation), same broad question: what can be read out of activations?

### Activation perturbation and steering
- **Turner et al. (2023)** *Activation Addition* / steering vectors: directly modifies residual-stream activations to steer behavior. Our perturbations live in the same regime but ask the dual question — not "what does perturbation do to behavior?" but "does the model *notice* the perturbation?"
- **Zou et al. (2023)** *Representation Engineering*: catalogue of activation-level interventions. Provides the methodological frame for thinking about which transformations are detectable/effective.

### Mathematical framework for transformer circuits
- **Elhage et al. (2021)** *A Mathematical Framework for Transformer Circuits*; **Olsson et al. (2022)** *In-context Learning and Induction Heads*. Foundational background on how transformer activations carry computation; the author has reproduced both in prior work (see resume entry on TransformerLens reproductions).

### VLM evaluation and failure modes
- **Tong et al. (2024)** *Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs*: documents systematic failure modes of VLMs on tasks they should pass. Related: VLM internal states do not always reflect what the model "knows."
- General VLM-safety literature: jailbreak resistance, hallucination, prompt-injection. None of this prior work specifically tests introspection over the vision channel; we fill that gap for one model.

### Situational awareness (terminology disambiguation)
The phrase "situational awareness" is overloaded in safety research. **Laine, Meinke, Evans et al. (2024)** *Situational Awareness Dataset* uses it in the behavioral / deceptive-alignment sense (does the model know it's being evaluated?). The introspective sense used in this work asks whether the model recognizes a-semantic activation perturbations to its own internal state. This work targets the latter; it does *not* speak to the former.

## Future / Ongoing Work

1. **Investigate other models.** Single-model evidence is not class-of-model evidence. The most important next step is replication on a second VLM with a different vision-projector architecture — first on **LLaVA-NeXT-7B**, then on **InternVL-2-8B** and a second-generation **Qwen-VL**. If the rotation-detected / rescale-invisible asymmetry survives across these, the mechanism story (asymmetric introspection driven by post-projector normalization) is a general property of vision-conditioned LLMs rather than a Qwen quirk.
2. **Close the normalization-absorption mechanism story.** Add a forward hook *post*-first-RMSNorm inside `layers[0]` and compare clean vs. α=2.0 activation statistics. A null difference there confirms the normalization account. A non-null difference rules it out and points to self-attention's intrinsic scale-equivariance (softmax(QK^T/√d) cancels uniform scale) as the absorber instead. Both are concrete and one hook apart.
3. **Validate the rotation result mechanistically.** AUROC = 1.000 is statistically stable but mechanism-unverified. Run open-ended generation under Haar rotation on 5–10 images and inspect the raw text. Coherent answers support real introspection; degenerate output (repetition, fallback tokens) would mean the AUROC reflects out-of-distribution model failure rather than introspective detection.
4. **Reconstruct the in-context probe with a meaningful design.** The current two-pass ICL has uninformative fewshot labels by construction. A real in-context test of perturbation detection requires perturbed fewshot images encoded on a separate forward pass and spliced into the query prompt at the embedding level.
5. **Test the distribution-mismatch theory directly.** Add a *random permutation* of the 3584 hidden dimensions as a fourth perturbation family — norm-preserving (like rotation) but inner-product-disrupting in the LLM-decoder-input subspace (unlike rotation). The decoder-input-distribution-mismatch theory predicts AUROC ≈ 1.0; a pure norm-departure theory predicts AUROC ≈ 0.5. One additional sweep condition cleanly separates them.

## Scope and honest non-claims

- **One model.** Qwen2.5-VL-7B-Instruct. Single image distribution (50 COCO val2017 images at 448×448). Single hook site (post-vision-encoder, pre-LLM).
- **The "asymmetric introspection" framing is well-supported within this model and these perturbations.** It is *not* established as a property of VLMs in general.
- **The "LLM-internal RMSNorm absorbs rescale" claim is the most precise mechanism remaining consistent with the data, but it is *not* directly tested.** A post-first-RMSNorm hook would close this.
- **The in-context probe results are reported but not used as headline evidence.** The two-pass protocol fixes a v1 confound but introduces a new one (fewshot labels are uncorrelated with anything observable in the fewshot context). Inversion below chance on Gaussian noise (AUROC = 0.21) is consistent with multiple explanations including pure prompt-recency bias.
