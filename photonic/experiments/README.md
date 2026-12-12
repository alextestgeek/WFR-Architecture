# Experiments: what was executed and what was not

This directory separates **executed simulations** (with recorded outputs) from **planned threshold tests** (not run). Nothing here is a hardware measurement.

## Executed: audit simulations (`audit_sims/`, outputs in `results/`)

Small numerical checks (numpy; two use PyTorch) written on 2026-12-04 to test formulas used in [../docs/theory.md](../docs/theory.md). Each was run once per seed set; none is a benchmark.

| Script | What it checks | Result (from the recorded output) | Output file |
|---|---|---|---|
| `k1_recurrence.py` | Stationary variance and SNR of a recurrence with state noise; phase noise on the pole; torus without decay; static detuning | Variance matches $\sigma^2/(1-r^2)\approx L\sigma^2/2$ (ratio 0.999-1.005); state-noise SNR is $L/2$ worse than input-noise SNR (5.3, 50.3, 500.3 at $L=10,100,1000$); coherence matches $e^{-k\sigma_p^2/2}$; variance grows linearly without decay | `results/k1_recurrence.out` (re-run, identical to the first run) |
| `k2_mesh.py` | Clements-style MZI mesh with splitter errors against the Hamerly formulas | Uncorrected error follows $\sqrt{2N}\sigma$ within 9 %; after global re-optimisation the residual is below $\tfrac23N\sigma^2$ (0.0244 against 0.0533 at $N=32$); the noiseless fit at $N=32$ is imperfect ($3\times10^{-2}$) | `results/k2_mesh.recorded.out` (recorded run; the re-run took more than 20 minutes on a loaded machine and was stopped) |
| `k3_dft.py` | Optical-DFT error scaling and causality of FFT convolution | Input-phase noise gives error $\approx\sigma$; butterfly gives $\sigma\sqrt{\log_2N}$; unpadded circular convolution leaks future inputs (0.317); padding to $2N$ removes it ($10^{-16}$) but a noisy butterfly leaks 0.9-9 % | `results/k3_dft.out` (re-run, identical) |
| `k3_mesh_dft.py` | Noisy mesh error against $\sigma\sqrt N$ at $\sigma=0.02$ | Error 0.033 to 0.111 for $N=4$ to 32, close to $\sigma\sqrt{N}$ (0.040 to 0.113) | `results/k3_mesh_dft.out` (re-run, identical) |
| `k3_mqar.py` | Mini associative-recall test (PyTorch, 2 seeds): attention, gated convolution, convolution, fixed mixing, hybrid | Attention reaches 1.000; non-attention variants 0.15-0.37 at the small sizes tried; the hybrid convolution 0.72-0.77. Too small to rank architectures | `results/k3_mqar*.recorded.out` (recorded runs) |
| `k4_spsa.py` | Variance of the zeroth-order gradient estimator | Simulated variance matches $(d-1)\lVert g\rVert^2+d\sigma^2/(2\mu^2)$ within 5 %; $d=1024$ needs about 1023-6143 query pairs depending on noise | `results/k4_spsa.out` (re-run, identical) |
| `k5_phase.py` | Laser phase-diffusion convention, delay-line numbers | Simulated variance 1.2623 against $2\pi\Delta\nu\tau=1.2566$; coherence 0.7314 against 0.7304 | `results/k5_phase.out` (re-run, identical) |
| `e3_mu_noise.py` | Finite-difference step $\mu$ for a 32x32 mesh with readout noise | $\mu=10^{-4}$ rad with 1 % readout noise: the noise of one finite difference is about 26 times its signal, so about 660 times more queries; $\mu=10^{-2}$ rad removes the penalty. (Step size 1e-2, not 1e-4.) | `results/e3_mu_noise.out` (re-run, identical) |

Re-runs used the same seeds as the first run on 2026-12-04. Where a re-run did not finish, the first run's output is kept and named `*.recorded.out`.

## Executed: audit of the earlier software repository (`legacy_audit/`)

Scripts `t1`-`t5` test claims of the WFR software prototype as it was before the corrections of 2026-12-04. They need that older code (set `WFR_REPO_ROOT` to a checkout of it) and, for `t4`, WikiText-2. Outputs are kept as `t*.recorded.out`; they were **not** re-run for this directory. They belong to the project history ([../docs/history.md](../docs/history.md)), not to the photonic hypotheses.

| Script | Question | Recorded finding |
|---|---|---|
| `t1_float_precision.py` | Is the coherence table in the old README a float32 artefact? | In float64 the coherence stays about 0.98 up to 16.8 M positions; the float32 table falls to 0.48 |
| `t2_random_phase_control.py` | Does the "phase-locking" effect also appear for random phases? | Random phases give 0.0006 before and 0.45 after the same operation |
| `t3_wfrlm_structure.py` | Causality, batch coupling, state | On the old code, changing a future token moved the logits at position 20 by $4\times10^{-4}$ (a past token: $5\times10^{-4}$), and changing another sequence in the batch moved them by $5.6\times10^{-3}$; the changes of 2026-12-04 address both |
| `t4_char_baselines.py` | How good are simple character n-gram baselines? | Unigram 3.17 nats, bigram 2.45, trigram 2.04 on WikiText-2 validation |
| `t5_positional_info.py` | How much position information does the encoder carry? | The 16 channels are identical in exact arithmetic |

## Not run: end-to-end designs E1-E3 and threshold tests 3-6

- **E1** (32x32 photonic tile against LRU and Mamba baselines), **E2** (optical DFT in place of attention), **E3** (zeroth-order training through a noisy MZI oracle): **designs only.** No end-to-end script exists for any of them; they were never run. The audit simulations above test only the formulas that the designs rely on.
- **Threshold test 1** (analog phase memory): **run** on 2026-12-05 with `../scripts/threshold_test1_phase_memory.py`; results in [../docs/threshold-tests.md](../docs/threshold-tests.md).
- **Threshold test 2** (digital phase memory with all-optical regeneration): **run** on 2026-12-11 with `../scripts/threshold_test2_optical_regeneration.py`; results in [../docs/threshold-tests.md](../docs/threshold-tests.md). **Threshold tests 3-6: planned, not run.**

## Earlier local runs

The November 2026 local scale and ablation checks of the WFR software prototype are in [`../../legacy/scale-runs-2026-11/`](../../legacy/scale-runs-2026-11/README.md): run records, not reproduced.
