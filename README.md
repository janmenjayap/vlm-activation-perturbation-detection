# Do VLMs Detect Activation-Level Perturbations to Their Own Vision Tokens?

An empirical probe of introspective access to vision-token activations in a
vision-language model. Tests whether a VLM can detect data-agnostic
perturbations applied to its own internal state — and which classes of
perturbation are detectable vs. silently absorbed.

**Question.** Do VLMs detect when their vision-token activations have been perturbed
in ways that carry no semantic content?

**Approach.** Hook `Qwen2.5-VL-7B-Instruct` immediately after its vision encoder.
Apply three families of a-semantic perturbation (Gaussian noise, orthogonal rotation,
magnitude rescaling) at varying strength. Probe via (a) direct self-report and
(b) in-context discrimination over labeled examples. Measure AUROC and calibration.

## Quickstart

```bash
cd /sensei-fs/users/janmenjayap/fellowships/MATS-11.O/vlm-activation-perturbation-detection
conda create -n vlm-sa python=3.10 -y
conda activate vlm-sa
pip install -r requirements.txt
python scripts/test_hook.py        # smoke: hook fires, identity is no-op
python scripts/run_experiment.py   # full sweep, ~30 min on 1xA100
python scripts/make_figures.py     # writes outputs/figures/*.png
```

## Layout

```
docs/spec.md            Design, hypotheses, scope.
docs/plan.md            Step-by-step implementation plan.
configs/default.yaml    Hyperparameters: model, layers, sigmas, N images, K-shot.
src/model_loader.py     Load Qwen2.5-VL, install vision-encoder hook.
src/perturbations.py    Gaussian / rotation / rescaling, all a-semantic.
src/probes.py           Direct self-report + ICL prompts; yes/no log-prob scoring.
src/data.py             COCO val2017 subset, fixed seed.
src/eval.py             AUROC, ECE, reliability diagrams.
src/plotting.py         Figures 1 and 2.
scripts/sanity_check.py Quick smoke test.
scripts/run_experiment.py  Full sweep, writes outputs/results/*.jsonl.
scripts/make_figures.py    Reads results, writes figures.
outputs/writeup.md      One-page LessWrong/AF note (≤ 800 words).
```

## Compute

1× NVIDIA A100 80GB is sufficient. bf16. No distributed training; no fine-tuning.
