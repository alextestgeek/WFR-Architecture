# Project evolution: from a software phase model to the physical question

This section continues the repository's earlier work; it does not restart it. Dates below are taken from the public commit log (author dates, UTC) and from the run records in [`legacy/scale-runs-2026-11/`](../../legacy/scale-runs-2026-11/README.md). Items that rest on run notes whose raw files were not preserved are marked **(notes)**. Nothing is dated that cannot be traced to a commit, a file, or a marked note.

## Timeline

| Date | What happened | Evidence |
|---|---|---|
| 2026-03-30 to 03-31 | **Idea and first tests.** The first commit sets up the Wave-Fractal-Resonant (WFR) project: information encoded as wave phase, with resonance used instead of attention. A smoke test (Test 0) is committed as passed; memory and complexity runs on an A100 up to 100 million tokens; version 2.0 stability mechanisms; a sign fix in the homeostat (v2.1) and a 32-layer scaling test; experiments 03-05 (long-context stability, pattern formation, training sanity). The repository was created on GitHub on 2026-03-31 09:24 UTC. | commits `f273071` to `3e60959` (the log also holds a second "Initial commit" and a message mentioning a history purge) |
| 2026-04-01 | **Trainable prototype.** RFP training protocol v0, v0.2, v0.3; token-level language-model trainability (experiment 06); a tiered protocol suite; a precursor with a composite loss (experiment 07). | commits `983cecc` to `4a5d579` |
| 2026-04-04 | **Packaging and benchmarks.** Code extracted into a `wfr` package; WikiText character-level experiments (08) and parity set-ups; documentation synchronised with the experiment plan. | commits `18c82ed`, `9a9d618`, `8295c44` |
| 2026-04-30 | **Parity and long-context runs (experiment 09).** Language-model parity pair, long-context pair, a seed-43 repeat; README and docs index updated. This is the last commit before December. | commits `0fb0581`, `75cc396`, `edc0c5d` |
| 2026-05 to 2026-11 | No commits in the public repository. | commit log |
| 2026-11-24 | **Scale and ablation checks on a local Mac** (3 runs, character-level enwik8, ~5 M-parameter models): see the next section. | run records in `legacy/scale-runs-2026-11/` |
| 2026-11-25 | The WFR software model is closed as a new architecture: the parts that work match known mechanisms (phase rotation behaves like S4D/LRU diagonal state-space layers, fast weights like DeltaNet, the short convolution comes from the literature). | **(notes)** |
| 2026-12-04 | **External audit of the repository claims** and clean-up: relicensed from AGPL-3.0 to Apache-2.0, README rewritten to match the evidence, `LIMITATIONS.md`, code fixes with tests (future-token leak, batch coupling, fixed evaluation thresholds), personal data removed. The photonic research section (this directory) is added afterwards. | commits `5eb0c2e` to `0793c82` (PR #1 merged 2026-12-04 19:37 UTC) |

## November 2026: scale and ablation checks (local runs)

Setup, seeds and the exact noise definitions are in the [run-record README](../../legacy/scale-runs-2026-11/README.md). **These are run records, not reproduced results.** Every number below was re-read from the logs and JSON files on 2026-12-04; claims that could not be found in those files are listed afterwards.

**Confirmed from the files (24.11, one Mac, MPS backend, enwik8 characters, sequence length 256).**
- Validation cross-entropy (nats), fp32 evaluation, one trained model per architecture: phase layers with fast weights 1.307; phase layers without fast weights 1.388; Mamba-style baseline 1.331. The three models were trained in separate runs; no confidence interval over training seeds exists for this comparison.
- Quantisation, change in cross-entropy ($\Delta$CE, nats): 8 bit: $-0.011$ (phase, fast weights), $-0.009$ (phase, no fast weights), $+0.036$ (Mamba). 6 bit: $+0.035$, $+0.051$, $+0.022$. 4 bit: $+0.942$, $+0.841$, $+0.808$. So 8 bit is free for all, 6 bit costs the phase models slightly more, and 4 bit breaks all of them.
- Noise at 10 %: $\Delta$CE $+0.710$ (phase, fast weights), $+0.699$ (phase, no fast weights), $+0.011$ (Mamba). **Not like-for-like:** for the phase models "10 % noise" means a phase-angle perturbation of $2\pi\cdot0.10$ rad added at every step **plus** 10 % relative noise on all parameters **plus** noise on the fast-weight matrix; for Mamba it is 10 % relative noise on its state parameters only. The comparison therefore shows that the phase model is sensitive to a *much larger* perturbation; it does not show equal-footing robustness. The expected random-walk growth of accumulated angle noise, roughly $\delta\sqrt{T}$, is consistent with the code (independent noise per step) but was not measured.
- Recall task (multi-query associative recall, length 128, 800 steps, 2 seeds): the phase model with fast weights scores 1.000 at every quantisation and noise level, so that task cannot discriminate (our reading; the rejection of the task as too easy is **(notes)**). Without hybrid attention layers, the pure small Transformer reaches 0.17-0.18 and the pure Mamba-style model 0.03; the phase model without fast weights scores 0.17 (length 128, one seed) and 0.11-0.12 (length 256). Hybrids with one attention layer reach 0.99-1.00 (phase hybrid and Mamba hybrid alike). **Correction to a figure circulated in notes:** "about 0.17 for the phase core versus about 0.999 for a small Transformer" is not what these files show; 0.17 is shared by the phase core and the pure Transformer, and ~1.0 belongs to the hybrids.

**Not found in the preserved files (kept only as notes; raw files not preserved):**
- The 23.11 start of the series and the early wins at ~250k parameters and 320 steps. **(notes)**
- The preregistered 5-seed ablation (phase against a parameter-matched no-phase model and against a short convolution, recall with an unseen gap) with the kill criterion "phase not ahead of both controls by more than 2 sigma", and its outcome (core closed). **(notes)**
- A spread of 0.017 attributed to the fast-weights comparison: the files contain only the standard deviation over noise draws (0.010-0.023) and a single training seed.
- The 25.11 closing decision itself. **(notes)**

## Why this led to the photonic question

(The method and decision log are in [methodology.md](methodology.md).)

1. **WFR modelled information as wave phase in software.** Positions and tokens were turned into phases and combined by resonance, in place of attention.
2. **The audit showed that the software claims did not hold as stated** (2026-12-04, scripts in [`experiments/legacy_audit`](../experiments/legacy_audit)): the "constant memory" figure is the activation size of one parallel forward pass over position indices, while full memory grows linearly (54 GB at 100 M tokens); no state is carried between tokens; the "x42 phase-locking" effect is float32 rounding (exact arithmetic gives a coherence of about 0.98 at any length); the parity comparison used a 12.6k-parameter Transformer and both models stayed at unigram level; the future-token leak was real and has been fixed. What held: 32 parallel resonators run as described (with caveats), and the protocol work is sound.
3. **That left the physical question.** If phase is a software device, it adds nothing that known state-space layers do not already provide (confirmed by the November runs). But *physical* optical phase is a different resource: matrix operations in light are nearly free and fast, and the open question is whether the phase of light itself can carry information for AI and what physics limits it.
4. **The answer so far is bounded by diffusion.** A free optical phase random-walks as $\sigma=\sqrt{2\pi\Delta\nu t}$ ([theory.md](theory.md), hero figure), which is acceptable for computations lasting nanoseconds to microseconds and not for storage over milliseconds. This produces the working hypothesis: compute with light, keep long-lived state in something discrete, design layers to tolerate noise.

## Suggested lines for the main README

> **Project evolution.** The project started on 2026-03-30 as a software model that encodes information in wave phase (WFR). Experiments through April 2026 and local scale checks in November 2026 showed that its working parts match known state-space mechanisms. An audit on 2026-12-04 corrected the headline claims. The question then moved from software phase to physical phase: can the phase of light carry information for AI, and what limits it? The current work, with assumptions, theory, hypotheses and planned threshold tests, is in [`photonic/`](photonic/README.md); the history is in [`photonic/docs/history.md`](photonic/docs/history.md).

## Original encoder figure

The earlier hero figure of this repository, a phase portrait of the software encoder (not an optical device), is kept for reference in the repository history and the legacy README.
