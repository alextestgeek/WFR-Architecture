# 07. Experiment Plan

**Version:** 0.6.1  
**Date:** 30 April 2026  
**Status:** Approved

**Phase 0 summary (goals, theory mapping, exit criteria):** [`08-phase-0-plan.md`](08-phase-0-plan.md)

The plan starts the WFR theory check at the logical beginning: show that the architecture is viable before spending effort on more complicated learning mechanisms.

A later review of memory, phase-locking, and parity claims is in [`LIMITATIONS.md`](../LIMITATIONS.md). Statements below that say "O(1) memory confirmed" record the historical write-up. They are not a current claim that total memory is independent of length.

---

## How the checks are organized

- Start simple.
- First confirm that the system runs and produces a meaningful output.
- If a direction holds up, make the next check harder.
- Later work can emulate photonic, neuromorphic, and quantum hardware, for now on a GPU.
- Record each meaningful experiment with a conclusion and a version.

---

## Phase 0: Viability and stability (first experiments)

### Test 0 — Smoke test (viability)

**Goal:** Check that the base architecture starts and forms the expected structures.

**Status:** Finished (version 2.1 — theoretical compliance)

**Results:**
- The base architecture runs.
- All 4 layers can be active at once when the parameters are chosen carefully.
- Event-driven behavior was reported (many "silent" neurons). See [`LIMITATIONS.md`](../LIMITATIONS.md): spikes are computed densely.
- Best configurations: `target_mode="frequency"` and `target_mode="mean"`.

**Limits found in v2.0 and addressed in v2.1:**
- ~~Weak scaling (above 6–8 layers most levels were "dead")~~ — cause: an inverted sign in homeostatic regulation. After the fix, 32/32 layers were active.
- Parameters still need care (homeostatic regulation is the automatic part of that).

**Documentation:** [`docs/strategy-fractal-layers.md`](docs/strategy-fractal-layers.md)

### Memory and complexity test

**Goal:** Measure the theory's complexity and memory statements before moving on to training.

- Measure memory per token and forward-pass time.
- Contexts: 512 → 4096 → 16384 → 65536 → 131072 → 262144.
- Plots: memory per token, time vs context length, log-log plot.
- Use the best Test 0 configurations (Freq-Balanced / Mean-Balanced).

**Success criteria written at the time:**
- Memory per token stays O(1) or O(log n).
- Time scales better than O(n).
- Results are written down even when they contradict the theory.

**File:** `experiments/01-memory-complexity-test/run_memory_test.py`

**Status at the time of this plan:** finished, with an O(1) memory claim up to 100M tokens. Results: [`09-memory-complexity-test-plan.md`](09-memory-complexity-test-plan.md). That O(1) wording is corrected in [`LIMITATIONS.md`](../LIMITATIONS.md): the figure is activation memory of one forward pass. The script now reports state memory separately from activation memory and calls `torch.cuda.synchronize()` around CUDA timing. This plan update does not rerun the 100M probe.

### Layer scaling test (Experiment 02)

**Goal:** Check scaling to 32 fractal layers with the v2.1 stabilizers.

**Status:** Finished — 32/32 layers active. A critical homeostatic bug was found and fixed.

**File:** `experiments/02-layer-scaling-test/run_layer_scaling_test.py`

**Results:** all 4 frequency strategies × 5 depths (4–32) × 3 contexts (512, 8K, 131K). Details: [`03-theory.md`](03-theory.md) section 8.

### Test 1 — Long-context stability (Experiment 03)

**Goal:** Check that the internal pattern structure stays stable as context length grows.

**Status:** Finished — 5/6 subtests passed after a methodology fix. The only FAIL (spike distribution) was attributed to untrained weights.

**File:** `experiments/03-long-context-stability/run_stability_test.py`

**Difference from the memory test:** the memory test measured aggregate metrics (overall RC, total time, memory). This test measures internal structure:

- Lengths: 512 → 4096 → 16384 → 65536 tokens.
- 6 subtests:
  1. **Determinism** — one input gives an identical output (max Δ < 1e-6).
  2. **Phase encoding stability** — the phase at position p is the same in any context.
  3. **Cross-context standing wave** — standing wave on a shared prefix (cosine similarity > 0.95).
  4. **Windowed RC** — sliding-window RC, no dead zones (CV < 0.15).
  5. **Spike distribution** — spike uniformity (max/min ratio < 3.0).
  6. **Depth coherence** — RC does not collapse at the end (Q4/Q1 > 0.85).

**Success criteria:**
- All 6 subtests pass.
- Patterns do not fall apart as context grows.
- The system stays stable.

### Test 2 — Basic pattern formation (Experiment 04)

**Goal:** Check that different synthetic position orders produce distinguishable standing-wave signatures ([`03-theory.md`](03-theory.md), section 5), with no training.

**Status:** Finished — distinguishability and repeatability met the PASS thresholds. "STRONG" (<0.995) was not met.

**File:** `experiments/04-basic-pattern-formation/run_pattern_test.py`

**Method:** six pattern classes of one length (linear, reverse, mod, stride, shuffle, two_blocks). The signature is the standing-wave profile by quarters plus spikes plus RC. Warm-up is linear, then homeostatic updates are frozen. Optional: phase noise after the WPE.

**Criteria (see the experiment README):** **PASS** for distinguishability means the maximum pairwise cosine of signatures from different classes is < 0.99999 (normalized vectors are not almost identical). **STRONG** means that maximum is < 0.995. On the recorded run STRONG failed (close pairs such as stride/shuffle). PASS does not claim strong separation for every pair.

**Results:** [`experiments/04-basic-pattern-formation/README.md`](../experiments/04-basic-pattern-formation/README.md)

---

## Phase 1 — Training and RFP

**Master plan:** [`10-phase-1-plan.md`](10-phase-1-plan.md) (goals, success criteria, caveats, experiment index).

### Test 3 — RFP training sanity (Experiment 05)

**Goal:** Check that gradients pass through WFR (WPE, resonance, surrogate spike) and that loss falls on a toy next-token task with fixed train/val batches. Before training, a precheck covers Phase 0 consistency, the homeostatic sign, and the formula for \(L\).

**Status:** Passed — short enhanced run (`--epochs 30`, **2026-03-31**, NVIDIA A100 80GB, remote server; workflow in the local `RULES.md`).

**Results (short test):**

| Check | Outcome |
|----------|------|
| Precheck (`phase0_params_in_wfr`, `homeostatic_sign`, `loss_formula`) | all OK |
| Device | `cuda` |
| Val total \(L\) | 6.264 → 3.571 (best **3.534** at epoch 14) |
| Val CE | 6.264 → 3.571 (best **3.534** at epoch 14; \(\ln 32 \approx 3.466\)) |
| Gradient L2 (first step) | ≈ 4.03 |
| PASS by the README criteria | **yes** (val total and val CE decreased) |
| `--strict` (best val CE < \(\ln V - 0.02\)) | **no** (best CE is slightly above the threshold) |

**Artifacts:** [`training_sanity_enhanced_20260331_1630.json`](../experiments/05-rfp-training-sanity/outputs/training_sanity_enhanced_20260331_1630.json), `training_sanity_enhanced_curves_20260331_1630.png`, `run_training_sanity_gpu_20260331.log` — see [`experiments/05-rfp-training-sanity/README.md`](../experiments/05-rfp-training-sanity/README.md).

**PASS criteria:** see the experiment README (final metrics, nonzero gradients, lower val loss; optional `--strict`).

### Test 3b — Full Phase 1 protocol (same Experiment 05)

**Goal:** record training with the full objective \(L\) from section 6 and compare it with CE-only training on the same data ([`run_full_training.py`](../experiments/05-rfp-training-sanity/run_full_training.py), experiment README).

**Status:** implemented in the repository. A recorded GPU run is whatever `training_full_protocol_*.json` artifacts exist under `outputs/`.

**Run:** `python experiments/05-rfp-training-sanity/run_full_training.py` (see the experiment README; for debugging: `--epochs 30 --no-strict`).

### Test 4 — RFP v0 (Experiment 06)

**Goal:** add Resonant Field Plasticity v0 on top of Adam and the section 6 objective \(L\): explicit updates for `frequency`, `phase_bias`, and `decay` on `WFRNetwork`; content channel and readout in `WFRLM`; optional `rfp_step_v01` (cosine between layers).

**Status:** implemented. A short A/B on fixed batches is [`experiments/06-rfp-v0/outputs/ab_rfp_baseline.json`](../experiments/06-rfp-v0/outputs/ab_rfp_baseline.json). Full primary metrics (CE vs baseline, spike rate 0.18–0.32) were left for Phase 2 long runs.

**Documentation:** [`11-rfp-v0-spec.md`](11-rfp-v0-spec.md), [`experiments/06-rfp-v0/README.md`](../experiments/06-rfp-v0/README.md).

**Run:** `python experiments/06-rfp-v0/test_rfp_vs_baseline.py --quick` (omit `--quick` for a longer run).

### Experiment 08 — WikiText (character LM) and the Phase 2 protocol

**Goal:** a real corpus (WikiText-2 raw), a comparison of input schemes, and one suite that ties the theory to measurements: Adam vs RFP, `absolute` vs `token_as_pos`, a `content/off` control, and a report of CE plus RC/spike.

**Status:** protocol and scripts are in the repository (`run_theory_phase2.py`, `test_input_schemes.py`). Full GPU artifacts are under `experiments/08-wikitext-rfp/outputs/`.

**Documentation:** [`experiments/08-wikitext-rfp/README.md`](../experiments/08-wikitext-rfp/README.md).

### Experiment 09 — LM parity (Transformer baseline, roadmap stage A)

**Goal:** the same character WikiText and window protocol as Experiment 08, plus a minimal causal Transformer, so the val-CE gap is measured (`docs/12-wfr-llm-breakthrough-roadmap.md`, section A).

**Status:** **A1–A3**; readout sweep **3/8/16/32**; **B1** (D=16/32 × linear + MLP64) — [`runs/04_b1_mlp_matrix_20260403`](../experiments/09-lm-parity/outputs/remote_a100/runs/04_b1_mlp_matrix_20260403) (**H2** in [`14-core-readiness-and-breakthrough-matrix.md`](14-core-readiness-and-breakthrough-matrix.md)). **B3:** [`remote_gpu_b3_confirm.sh`](../experiments/09-lm-parity/remote_gpu_b3_confirm.sh) at `readout=16`. Index: [`outputs/remote_a100/README.md`](../experiments/09-lm-parity/outputs/remote_a100/README.md). Snapshot: [`13-project-status-snapshot.md`](13-project-status-snapshot.md).

**Run:** `run_transformer_char_baseline.py` (A1); **`run_parity_pair.py --fair-parity`** (A2); sweep: `PARITY_READOUT_DIMS="3 8 16 32" bash remote_gpu_parity.sh`; B1: `bash remote_gpu_b1_mlp_matrix.sh`; B3: `bash remote_gpu_b3_confirm.sh`.

The parity and WikiText train scripts now take `--seeds` (default 5). That default changes how many runs one command starts. It was not executed for a new GPU result in this change.

---

## Phase 3+ — Next steps: running, wave, accuracy, trainability

The task is to tie four statements to a protocol and to artifacts, separately from architecture marketing.

| Pillar | What is being shown | "Enough for us" | Where | Order |
|--------|------------------------|-------------------------------|-----------|---------|
| **1. The model runs** | Forward is stable, outputs are finite, core + WFRLM build on the target machine; a regression does not break Phase 0. | Smoke OK; after edits to `wfr/core.py`, rerun `00-smoke-test` (and, when time allows, one test from 01–02); for LM, one `--quick` parity or train without OOM. | `experiments/00-smoke-test/run_smoke_test.py`; `python -m pytest` on the repo tests; `run_parity_pair.py --quick --fair-parity` | **Always** before long GPU runs |
| **2. Context shapes the wave** | Input length or content **changes** the observed field (phases, standing wave, RC) in a predictable way; with tokens, "content on" differs from "positions only". | Phase 0: prefix stability across context lengths (Exp 03), distinguishable synthetic orders (Exp 04). LM layer: `content_delta` off gives a different wave/CE profile than on. | `experiments/03-long-context-stability/`; `experiments/04-basic-pattern-formation/`; Exp 08 `content` ablation; Exp 09/08 layer logs when needed | **Partly done** (0–4); for LM, a short checklist after each large readout or core change |
| **3. Accuracy (LM)** | On **one** corpus and val CE, the model does not break relative to an honest baseline at a comparable parameter budget. | Fair-parity table: Δ(WFR−TF). **B1** is recorded in [`runs/04_b1_mlp_matrix_20260403`](../experiments/09-lm-parity/outputs/remote_a100/runs/04_b1_mlp_matrix_20260403). Stage **D.1** (a pair of context lengths): two A100 JSON files and **H6** in [`14` section 3](14-core-readiness-and-breakthrough-matrix.md). See also [`12-wfr-llm-breakthrough-roadmap.md`](12-wfr-llm-breakthrough-roadmap.md) for stages C–F. Treat the headline parity as inconclusive until [`LIMITATIONS.md`](../LIMITATIONS.md) is read. | Exp 09, `remote_gpu_*` | Recorded next: combo B3 at D=32; further D measurements at other \(T_1,T_2\), another seed, and a sliding window on the Transformer if needed |
| **4. Trainability** | Gradients flow; CE (or the agreed objective) **falls** on fixed batches or a corpus, without RC collapsing to zero as the only explanation. | Exp 05: nonzero gradient, lower val; Exp 08: epoch curves; parity: best val CE better than a chance level; `--match-lr` or more epochs when needed. | `experiments/05-rfp-training-sanity/`; `run_wikitext_train.py`; Exp 09 | **In parallel** with B1; do not confuse this with an "RFP breakthrough" |

**Practical order:**

1. Regression **(pillar 1)** after any core or LM edit.
2. A short **(pillar 2)** WikiText check: content on vs off should change CE; if that is disputed, point at Exp 03–04.
3. A long GPU run **(pillar 3)** only after the readout loop (B1/B3 in [`14-core-readiness-and-breakthrough-matrix.md`](14-core-readiness-and-breakthrough-matrix.md)) is closed.
4. A log **(pillar 4)** for every run: best val CE, epochs to plateau, and the first-step gradient when useful (as in 05).

**Link to the theory:** the idea that "the wave carries context" for an LM is written in [`03-theory.md`](03-theory.md) sections 10–11. The measurable criteria do not replace that picture. They record whether the picture conflicts with the metrics.

### Ten-step checklist before a PR (`wfr/core.py`, `wfr_lm.py`, Exp 08–09 CLI)

All commands from the **repository root**. A small PR needs steps **1–5**. If resonance, phases, or the standing wave change, add **7** (and **8** if needed).

One Windows sequence: [`experiments/09-lm-parity/run_local_pr_checklist.ps1`](../experiments/09-lm-parity/run_local_pr_checklist.ps1) — steps 1–6, optional 7–8 (`-SkipOptional` skips 7–8), then `verify_theory_calibration.py` and `verify_longcontext_artifacts.py`.

| # | Command | PASS |
|---|---------|------------|
| 1 | `python -m compileall -q wfr wfr_lm.py wfr_rfp.py` | Exit code 0, no SyntaxError |
| 2 | `python experiments/00-smoke-test/run_smoke_test.py` | Finishes without an exception; a success message at the end |
| 3 | `python -m pytest -q --tb=short` | 0 failed (warnings such as pytest-asyncio are acceptable) |
| 4 | `python experiments/09-lm-parity/run_parity_pair.py --quick --fair-parity --seeds 1` | Exit 0; `experiments/09-lm-parity/outputs/parity_pair_*.json` has finite `wfr_best_val_ce` and `transformer_best_val_ce` (the JSON shape is now a `runs` list; pass `--seeds 1` for a single pair). WikiText-2 must be in `data/hf/` per [`data/hf/README.md`](../data/hf/README.md) |
| 5 | `python experiments/09-lm-parity/run_transformer_char_baseline.py --quick` | Exit 0; baseline JSON under `experiments/09-lm-parity/outputs/` |
| 6 | *(Optional, readout/head only)* `python experiments/09-lm-parity/run_parity_pair.py --quick --fair-parity --seeds 1 --readout-feat-dim 16` | Exit 0; a wider readout does not break the pipeline |
| 7 | *(Optional, if `WFRNetwork` / standing wave / interference changed)* `python -m pytest experiments/03-long-context-stability/run_stability_test.py::test_1_determinism experiments/03-long-context-stability/run_stability_test.py::test_3_cross_context_standing_wave -q --tb=short` | Both tests passed (test_3 is the prefix wave at two context lengths) |
| 8 | *(Optional)* `python -m pytest experiments/08-wikitext-rfp/test_wikitext_smoke.py -q --tb=short` | passed (needs the corpus) |
| 9 | *(Only for disputed CUDA numbers)* upload via local [`RULES.md`](../RULES.md) section 6 and `experiments/08-wikitext-rfp/remote_sync_wikitext.ps1 -Direction upload`; on the server: `bash ~/Desktop/WFR-Memory-Test/_remote_gpu_check.sh` (CUDA + `run_parity_pair.py --quick --fair-parity`) | Output shows `CUDA True` and the GPU name; `parity_pair_*.json` on the server under `experiments/09-lm-parity/outputs/`; download with `remote_sync_wikitext.ps1 -Direction download` if needed |
| 10 | If the **contract** changes (new CLI flag, new core input): one paragraph in the PR and, if needed, a patch to [`03-theory.md`](03-theory.md) or the experiment README | The reviewer can see the code-to-doc link |

**Note:** step 4 covers trainability and accuracy only at a micro budget. It does not replace a long A100 run for a final Δ table.

### Remote GPU note (2026-04-04)

The agent manifests `.cursor/rules/wfr-agent-continuous-manifest.mdc`, `docs/17-agent-continuous-work-manifest.md`, and `docs/19-autonomous-research-agent-branch-a.md` were removed from the public tree in the cleanup commit. The working rule they stated remains: for heavy Experiment 09 runs, follow the local `RULES.md` sections 6–8 (and `remote_sync_wikitext.ps1` when needed). Final claims should cite GPU artifacts.

A connectivity check from the operator machine was: `plink` to `~/Desktop/WFR-Memory-Test`, `.venv/bin/python -c 'import torch; …'` with `torch.cuda.is_available() == True` on the internal network. The host address is not stored in this file.

### Agent session TASK-P3-D1 (2026-04-04, branch B)

Done against [`18-agent-task-p3-d1-longcontext.md`](18-agent-task-p3-d1-longcontext.md): a local `--quick --fair-parity` at `seq_lens=96,128` wrote [`longcontext_pair_20260404_192930.json`](../experiments/09-lm-parity/outputs/longcontext_pair_20260404_192930.json) (readout 3, 6 epochs, CPU, `peak_mib=None`). `verify_longcontext_artifacts.py` on `outputs/` — **PASS**. Micro metrics: at seq 96, Δ≈+0.089; at 128, Δ≈+0.115 (WFR worse than the Transformer on this budget; **do not** use this for **H6**). The GPU D.1 record is [`p1_p2_p3_20260403/longcontext_pair_20260403_185208.json`](../experiments/09-lm-parity/outputs/remote_a100/runs/p1_p2_p3_20260403/longcontext_pair_20260403_185208.json) (CUDA).

### Agent session TASK-P3-D1 (2026-04-06, branch A, A100)

`remote_sync_wikitext.ps1 -Direction upload`, then on `<REMOTE_HOST>` in `~/Desktop/WFR-Memory-Test`: `bash experiments/09-lm-parity/remote_gpu_longcontext_d32.sh` with `PARITY_INIT_SEED=43`, `PARITY_TRAIN_SEED=43` (batch 8 is the script default). GPU: NVIDIA A100 80GB. Downloaded artifact: [`experiments/09-lm-parity/outputs/remote_a100/runs/longcontext_d32_seed43_20260406/longcontext_pair_20260406_181502.json`](../experiments/09-lm-parity/outputs/remote_a100/runs/longcontext_d32_seed43_20260406/longcontext_pair_20260406_181502.json). `verify_longcontext_artifacts.py` — **PASS**. Metrics: seq 96 — Δ≈+0.0049; seq 512 — Δ≈−0.0314; peak_cuda_mib 23.644 and 55.55. Together with the 2026-04-03 run (seeds 42) this updated row **H6** in [`14`](14-core-readiness-and-breakthrough-matrix.md) section 3. These numbers are the recorded artifacts. This translation does not rerun them.

---

## Later steps (after Phase 0)

- Phase 1: closed against the plan — see [`10-phase-1-plan.md`](10-phase-1-plan.md); Experiment 05 (sanity), Experiment 06 (RFP v0).
- Phase 2: compare WFR modes (WikiText, RFP, twin CE-only) — Experiment 08.
- **Phase 3 (LM push):** [`12-wfr-llm-breakthrough-roadmap.md`](12-wfr-llm-breakthrough-roadmap.md) — parity (Experiment 09), capacity, scale, long-context difference, external check. Bottleneck and hypothesis matrix: [`14-core-readiness-and-breakthrough-matrix.md`](14-core-readiness-and-breakthrough-matrix.md). The four pillars are **this document, Phase 3+**.
- Phase 3 (hardware): emulation of specialized hardware — see also [`05-roadmap.md`](05-roadmap.md).

---

**Next document:** [05-roadmap.md](05-roadmap.md)

**Note:**  
Experiment results belong in this document or in a separate report that names the version.
