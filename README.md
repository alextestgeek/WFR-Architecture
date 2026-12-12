# WFR-Architecture

Can the phase of light carry information for AI? This repository is a photonic-phase study of that question. The earlier PyTorch prototype, which encoded sequences in wave phase and resonance, is where the question came from.

**Current working hypothesis (v0.1).** Long-lived state should live in discrete, stabilised phase states; continuous phase is used only for short computations.

## Results so far

| Test | Question | Verdict | Key numbers (ideal technology, 4 bits / 16 levels) | Report |
|------|----------|---------|----------------------------------------------------|--------|
| **Threshold test 1** | Can continuous analog phase act as memory? | Write-once: **waiting for technology**<br>Recurrent state: **pruned** (coherent states) | Write-once over 1 ms: linewidth ≤ 1.44 Hz, photon lifetime ≥ ~170 µs.<br>Recurrent (10⁶ steps): digitised refresh wins from 2–4 steps, ~1.1×10⁵× fewer photons (248 vs 2.8×10⁷). | [Test 1](photonic/data/threshold_test1_result.md) |
| **Threshold test 2** | Can digitised refresh stay all-optical (PSA phase regeneration)? | **Waiting for technology** (no physical ban found) | 10⁶ steps need 308–475 signal photons (0.04–0.06 fJ) vs 248 ideal snap.<br>Four gaps: 15th-order harmonic (only 4 levels shown on data), per-step amplitude clamp, relative linewidth ≤ ~10⁵ Hz, pump energy 0.94–8.9 pJ/symbol (6–560× above a 4-bit ADC). | [Test 2](photonic/data/threshold_test2_result.md) |

![Digitised refresh versus a recurrent analog phase](photonic/docs/assets/threshold_test1_digital.png)

*Threshold test 1: coherent-state photons per symbol versus rewrite depth for recurrent analog phase memory and digitised refresh.*

![All-optical phase regeneration: energy per symbol versus electronics](photonic/docs/assets/threshold_test2_energy.png)

*Threshold test 2: signal-light energy floor versus published optical PSA pump energies, a 4-bit ADC read, and coherent DSP electronics.*

A free optical phase can support fast, short-lived computation, but it does not stay stable long enough to act as memory, so long-lived state has to be held in something discrete.

![Phase error of a free-running optical carrier](photonic/docs/assets/hero_phase_diffusion.png)

*Phase error of a free-running optical carrier vs storage time for four sourced linewidth classes. Phase stays usable for nanosecond-to-microsecond computing but drifts beyond 1 rad before millisecond storage unless the linewidth is ≤159 Hz. Assumes white frequency noise; see `photonic/docs/theory.md`.*

## How we got here: the research map

![Research map](photonic/docs/map.png)

Read the map from top to bottom (45 nodes, 39 ideas: 11 alive, 12 needs check, 6 waiting for technology, 1 needs new theory, 9 pruned). It starts at the central question, states the fundamental limits that apply to every line, shows three lines of candidate ideas coloured by screening status, gathers what remains into three syntheses, and ends at working hypothesis v0.1. Threshold tests 1 and 2 have been run as simulations; planned tests 3–6 are in [photonic/docs/threshold-tests.md](photonic/docs/threshold-tests.md). Full write-up and method: [photonic/](photonic/README.md) and [photonic/docs/methodology.md](photonic/docs/methodology.md). No optical hardware result is claimed.

## Status (December 2026)

This repository's PyTorch prototype is closed: a record of the experiment, not an active model line. A December 2026 audit found that the headline claims do not hold as stated: total memory grows with length, the reported phase-locking gain is a float32 artifact, and the language-model comparison is inconclusive. What still stands is the reproducible code, the causality and eval-mode fixes with tests, and the multi-scale phase encoder as an idea. The full correction is in the history section below, in [LIMITATIONS.md](LIMITATIONS.md), and in [photonic/docs/history.md](photonic/docs/history.md).

## What the code does

It is a software simulation. Token embeddings and the readout still use linear layers (`nn.Linear`).

Positions go through a wave phase encoder: a sum of frequency channels plus a smaller fractal (log-position) term, wrapped to \([0, 2\pi)\). A stack of resonance layers turns those phases into a per-position amplitude. Spikes are computed densely at every position and enter the readout only as scalars. The readout is a linear layer or a small MLP. The forward pass does not keep a recurrent state.

Homeostatic threshold updates run only in training, and only when that flag is on. Eval mode does not change thresholds. `WFRNetwork.warm_up_homeostat()` is the explicit warm-up. The scalars `rc` and `energy` that enter the logits are causal and per example.

Tests on CPU: `python -m pytest tests/`. License: Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).

## Project history / archived plans

> **Project evolution.** The project started on 2026-03-30 as a software model that encodes information in wave phase (WFR). Experiments through April 2026 and local scale checks in November 2026 showed that its working parts match known state-space mechanisms. An audit on 2026-12-04 corrected the headline claims. The question then moved from software phase to physical phase: can the phase of light carry information for AI, and what limits it? The current work, with assumptions, theory, hypotheses and planned threshold tests, is in `photonic/`; the history is in `photonic/docs/history.md`.

The notes below are the record of earlier plans. They are not the current claim set. The linked files are unchanged by this page.

![Multi-scale encoder phases](docs/assets/hero_attractor.png)

*Multi-scale encoder phases from the phase encoder in this repo. Left: the fractal term versus position for five channels. Right: the six fractal levels that sum into channel 0. Software simulation from `scripts/render_attractor.py` (seed=42, 512 positions, untrained `WavePhaseEncoder`, 16 channels, 6 fractal levels, phase lock off, CPU). Not an optical measurement. The power-of-two carriers are exact multiples of \(2\pi\) in real arithmetic, so the wrapped phase stays near angle 0; these curves are the small fractal term (about ±0.2 rad), not a learned attractor.*

### What the December 2026 audit corrected

The runs did not show O(1) total memory. The figure of about 492 bytes is peak activation memory per position in one forward pass over integer positions, with no text. Total memory grows with length, so it is O(N). The model carries no recurrent state from token to token, and recall was not tested. The published “phase-locking” gain is a float32 artifact. In exact arithmetic, \(2\pi \cdot 2^m \cdot i\) is a multiple of \(2\pi\), so that carrier does not drift; after the locking step subtracts each group’s mean phase, pure noise sits near RC 0.45, and the reported 0.464 at 100M positions is that noise level. Language-model parity is inconclusive. On character WikiText-2 both this model and a tiny causal Transformer reached a cross-entropy near 3.1, close to a unigram baseline. That Transformer had `d_model=8` and about 12.6k parameters, the comparison used one seed, and the best epoch was chosen on the validation set.

### Long forward passes (historical A100 table)

One forward pass over `torch.arange(N)` was timed on an NVIDIA A100 80GB, up to 100,000,000 positions. **VRAM** is peak memory of that pass (it grows with N). **Bytes/position** is that peak divided by N. It is not a recurrent memory and not a claim that total memory is independent of length. **RC** was computed in float32. Those columns are not evidence that phase locking preserved coherence. The v1.0 value 0.011 and the v2.0 value 0.464 at 100M positions are the artifact described above. This table was not rerun for the current code.

| Positions | Peak VRAM | Peak activation bytes/position | Time | RC v1.0 (float32) | RC v2.0 (float32) |
|-----------|----------|-----------|----------|-----------|-----------|
| 512 | 0.3 MB | 492 bytes | 0.14 s | 0.93 | 0.97 |
| 131,072 | 68.8 MB | 492 bytes | 0.004 s | 0.46 | 0.71 |
| 1,048,576 | 550 MB | 492 bytes | 0.013 s | 0.28 | 0.61 |
| 16,777,216 | 8.4 GB | 492 bytes | 0.092 s | 0.05 | 0.48 |
| 100,000,000 | 54.1 GB | 492 bytes | 2.71 s | 0.011 | 0.464 |

Source write-up: [`docs/09-memory-complexity-test-plan.md`](docs/09-memory-complexity-test-plan.md). A later homeostat sign fix kept 32 parallel resonators active by construction; that is not selective sparsity. Table and protocol: [`experiments/02-layer-scaling-test/`](experiments/02-layer-scaling-test/).

### Pattern signatures and the language-model comparison

With no training, six synthetic position orders at length 4096 produced aggregated signatures that were not identical (Experiment 04). The pass bar was a pairwise cosine below 0.99999. Stronger separation (below 0.995) was not met. Write-up: [`experiments/04-basic-pattern-formation/README.md`](experiments/04-basic-pattern-formation/README.md).

Experiment 09 compared this model with a minimal causal Transformer on character WikiText-2 under a stated protocol (`--fair-parity`, matched parameter count, shared validation split). The outcome is the inconclusive comparison in the audit correction above, not a win over ordinary Transformers. Scripts and old GPU JSON files: [`experiments/09-lm-parity/README.md`](experiments/09-lm-parity/README.md).

Resonant Field Plasticity (RFP) and the “LLM breakthrough” stages A–F were research plans on top of these toy runs. They are not established results. Specs and roadmaps remain in the docs linked below.

### Where the old plans live

- [`docs/00-overview.md`](docs/00-overview.md)
- [`docs/02-architecture.md`](docs/02-architecture.md)
- [`docs/03-theory.md`](docs/03-theory.md)
- [`docs/07-experiment-plan.md`](docs/07-experiment-plan.md)
- [`docs/08-phase-0-plan.md`](docs/08-phase-0-plan.md)
- [`docs/10-phase-1-plan.md`](docs/10-phase-1-plan.md)
- [`docs/11-rfp-v0-spec.md`](docs/11-rfp-v0-spec.md)
- [`docs/12-wfr-llm-breakthrough-roadmap.md`](docs/12-wfr-llm-breakthrough-roadmap.md)
- [`docs/13-project-status-snapshot.md`](docs/13-project-status-snapshot.md)
- [`docs/14-core-readiness-and-breakthrough-matrix.md`](docs/14-core-readiness-and-breakthrough-matrix.md)
- [`docs/16-next-phases-verified.md`](docs/16-next-phases-verified.md)
- [`experiments/05-rfp-training-sanity/README.md`](experiments/05-rfp-training-sanity/README.md)
- [`experiments/06-rfp-v0/`](experiments/06-rfp-v0/)
- [`experiments/08-wikitext-rfp/README.md`](experiments/08-wikitext-rfp/README.md)
- [`data/hf/README.md`](data/hf/README.md) (WikiText-2 is CC BY-SA)

Code map: `wfr/` (encoder, resonance, losses), `wfr_lm.py`, `wfr_rfp.py`, `experiments/00-smoke-test/` through `experiments/09-lm-parity/`, `tests/`, `tools/visualizer/`. From the repo root, `pip install -e .` installs the package in editable mode.

**Principle:** experimental honesty matters more than confirming a hypothesis.
