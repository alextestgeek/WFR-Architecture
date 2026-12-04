# 18. Agent task: stage P3 — D.1 long context (fair parity and memory)

**ID:** `TASK-P3-D1`  
**Date:** 4 April 2026  
**Links:** [`16-next-phases-verified.md`](16-next-phases-verified.md) section 3 P3, [`14-core-readiness-and-breakthrough-matrix.md`](14-core-readiness-and-breakthrough-matrix.md) **H6**, [`12-wfr-llm-breakthrough-roadmap.md`](12-wfr-llm-breakthrough-roadmap.md) stage D.

This file is an agent work brief. It was kept because the cleanup request named `docs/17*` and `docs/19*`, not this file. The linked manifest `docs/17-agent-continuous-work-manifest.md` is no longer in the public tree.

---

## Why this task exists

The WFR claim about **long context and memory** was the least measured claim on paired LM runs. Documents `16` and `14` say **U6 / H6** need a canonical D.1 report (`96` vs `512`, or another pair) with **CE, wall time, and peak CUDA** in one JSON.

This task does **not** replace the core and does **not** switch the model to a standard LLM. It uses the existing [`run_longcontext_pair.py`](../experiments/09-lm-parity/run_longcontext_pair.py) plus fair parity.

---

## Constraints

Do not add self-attention to `wfr/core.py`. Unless a separate RFC is opened, changes stay in launch scripts, docs, and verification.

---

## Branch A — full run (A100 or the remote server)

1. Sync the repository to the server (as in `experiments/08-wikitext-rfp/remote_sync_wikitext.ps1` and local `RULES.md` section 6).
2. Normalize CRLF and permissions:
   ```bash
   sed -i 's/\r$//' experiments/09-lm-parity/remote_gpu_longcontext_d32.sh
   chmod +x experiments/09-lm-parity/remote_gpu_longcontext_d32.sh
   ```
3. Default launch (readout 32, seq `96,512`, 48 epochs, the same batches as parity):
   ```bash
   bash experiments/09-lm-parity/remote_gpu_longcontext_d32.sh
   ```
   On OOM at the long length: `PARITY_BATCH=8 bash experiments/09-lm-parity/remote_gpu_longcontext_d32.sh`.
4. Download artifacts. Put the JSON and the log in **`experiments/09-lm-parity/outputs/remote_a100/runs/<tag>/`** (same layout as other A100 runs; see [`09-lm-parity/README`](../experiments/09-lm-parity/README.md)).
5. Check the structure locally:
   ```powershell
   python experiments/09-lm-parity/verify_longcontext_artifacts.py experiments/09-lm-parity/outputs/remote_a100/runs/<tag>
   ```
6. **Update the docs:**
   - [`14-core-readiness-and-breakthrough-matrix.md`](14-core-readiness-and-breakthrough-matrix.md) section 3: row **H6** — status, date, path to the JSON; a short note on how Δ and `peak_cuda_mib` for WFR vs the Transformer move as `seq_len` grows (from the nested `parity_payload`).
   - [`13-project-status-snapshot.md`](13-project-status-snapshot.md) — a paragraph on D.1 / long context with a link to `runs/…`.
   - If needed, one line in [`experiments/09-lm-parity/README.md`](../experiments/09-lm-parity/README.md) in the D.1 section.

### Branch A done when

- A valid `longcontext_pair_*.json` exists (`verify` exit 0).
- Section **14** has an updated **H6** row that links the file.
- The commit shows **two** `seq_len` values and, for each, **delta_best_val_ce** and **peak_cuda_mib** (or an explicit "CPU" if the run had no CUDA — that is a **draft**, not a close of H6).

---

## Branch B — local only (no GPU)

Goal: do not block other work; prepare and check the chain.

1. Confirm the script starts and writes JSON:
   ```powershell
   cd c:\WFR-Architecture
   python experiments/09-lm-parity/run_longcontext_pair.py --quick --fair-parity --seeds 1 --seq-lens 96,128
   ```
2. Run `verify_longcontext_artifacts.py` on `experiments/09-lm-parity/outputs` (or on the fresh JSON).
3. If the README or `NEXT_PHASE_RUNBOOK.md` is unclear (environment variables, the copy step into `runs/`), make a **minimal patch** and point at this task **18**.

Branch B **does not close** H6 on the A100 table. In section 14, mark it as "local script or doc regression" when there is no GPU JSON.

`--seeds` now defaults to 5. The command above passes `--seeds 1` so a local check stays one pair of lengths.

---

## End-of-session report

Short, in the commit or at the end of `07-experiment-plan.md`:

- Which branch (A or B).
- Path to the JSON and the log.
- Numbers: for each `seq_len`, best val CE for WFR and the Transformer, Δ, peak MiB, wall seconds.
- Next step (for example another seed, `PARITY_EPOCHS=96`, or a Transformer window — only if a separate hypothesis and an RFC exist).

---

*After branch A is closed, keep the H6 row under the rule in [`14` section 4 item 6](14-core-readiness-and-breakthrough-matrix.md) (a second run if the result is disputed).*
