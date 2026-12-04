# Scale and ablation checks, 24 November 2026 (local runs)

Run records of the last software-side checks of the WFR "phase" sequence model, before the project moved to the physical question
(see [`../../photonic/docs/history.md`](../../photonic/docs/history.md)). They are **run records**, not a reproduced benchmark: the logs and result
files were copied from the machine that produced them, the runs have not been re-executed for this repository, and the model
checkpoints were not kept.

## Setup (from the logs and source)
- Hardware: one Mac, PyTorch 2.8.0 on the MPS (Apple GPU) backend, Python 3.9. Not a cluster, not an A100.
- Data: character-level **enwik8** (first 90,000,000 bytes train, next 5,000,000 validation), vocabulary 256, sequence length 256, batch 12.
  The raw file is not included; it is the public Hutter-prize corpus (<http://mattmahoney.net/dc/enwik8.zip>). A copy of tinyshakespeare
  existed in the source folder but was not used by these runs and is not included (public: <https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare>).
- Synthetic task: multi-query associative recall (MQAR), sequence lengths 128 and 256, 12 key-value pairs at T=128.
- Models (about 5 M parameters): `phase` = complex diagonal ("torus") state-space layers, with fast weights (delta rule) or without (`phase_nodelta`);
  `mamba` = Mamba-style SSM; `tf` = 6-layer causal Transformer; `hyb_phase` / `hyb_mamba` = the same recurrent layers plus one attention layer. Code: `src/models.py`.
- Seeds: LM runs seeds 0 and 1 (run 1 only), MQAR seeds 0 and 1; the quantization/noise study (run 3) is a **single trained model per architecture (seed 0)**;
  "±" in the log is the standard deviation over noise draws at evaluation time, not over training seeds.
- Personal paths in the logs were replaced by `~/`. Nothing else was edited.

## Files
| File | What it is |
|---|---|
| `logs/run.log` | Run 1, 24.11 07:57–11:49 (Moscow time): step benchmarks, LM validation CE (5 M models, seeds 0–1), first MQAR job. Ends with `DONE` after 3.9 h (13,943 s). |
| `logs/run2.log`, `results/run2.json` | Run 2, 24.11 12:29–13:47: 3000-step training of `phase_nodelta` and `mamba` with quantization/noise evaluation, then MQAR for 2 seeds. The Mamba noise evaluation **failed** (device error visible in the log); it was redone in run 3. |
| `logs/run3.log`, `results/run3.json` | Run 3, 24.11 14:26–16:17: Mamba noise re-evaluation, training of `phase` with fast weights (3000 steps), 8/6/4-bit quantization and 1/3/10 % noise for all three, MQAR T=128/256 for phase+delta. |
| `results/scale_all.json`, `bench.json`, `plan.json` | Step-time benchmarks and the step/seed plan computed from them (15 M models were skipped: `do_15m=false`). |
| `src/` | Code that produced the records (`models.py`, `run2.py`, `run3.py`, `run_scale.py`, `data_utils.py`). `models.py.bak_pre_run3` is not included. |

## How the noise conditions differ (important for reading the tables)
- Quantization: weights, activations and the runtime fast-weight matrix W are quantized to 8/6/4 bits for the phase model; for Mamba, weights and activations.
- "Noise p %" for the **phase** model = phase-angle noise (standard deviation p turns, i.e. 2πp rad, added to the rotation angle at every step) **plus**
  relative Gaussian noise p on **all** floating-point parameters **plus** noise on the runtime fast-weight matrix W.
  For **Mamba** = relative Gaussian noise p on its state parameters only (`A_log`, `D`, `dt_proj`, `x_proj`).
  The two perturbations are **not equivalent in size**, so the phase-versus-Mamba noise comparison is indicative only.
- Reported delta-CE is cross-entropy in nats relative to the model's own fp32 evaluation.

See `../../photonic/docs/history.md` for how these records are used and what they do and do not show.
