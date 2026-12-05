# Threshold tests

A threshold test sweeps a technology parameter (laser power, linewidth, loss, squeezing, ...) to find where an idea starts to work. If an idea fails even with ideal technology it is a real prune; if it works beyond some value, that value becomes the concrete *needed vs now* number.

> **Status: test 1 has been run (simulation, 2026-12-05); tests 2-5 are planned, not run.** No result in this section is a measurement. The other simulations that have been executed are the audit simulations described in [../experiments/README.md](../experiments/README.md).

## Test 1: Revisit analog phase memory with ideal technology

- **Sweep:** laser linewidth (31 mHz to 200 kHz), storage loss, readout noise
- **Question:** Does continuous phase memory over N tokens work with ideal technology? Reference points: 1 rad after 1 ms needs dnu <= 159 Hz; Q = 1.2e12 for a 1 ms photon lifetime; 1 us of delay ~ 75 m of waveguide.
- **Pass/fail rule:** If yes: "pruned" becomes "waiting for technology" with thresholds. If it fails even then (shot noise in readout, error accumulation in the computation itself): stays pruned.
- **Map nodes:** Continuous phase stores itself, Limit: laser phase diffusion, Memory in phase

**Status: run (2026-12-05).** Script: [`scripts/threshold_test1_phase_memory.py`](../scripts/threshold_test1_phase_memory.py) (numpy, seed 20261205); checks: [`tests/test_threshold_test1.py`](../tests/test_threshold_test1.py). Simulation, not a measurement.

**Prior art (not re-derived, only sanity-checked).** The readout limit of a coherent state is established: phase variance $1/(4n)$ for a canonical or adaptive measurement and $1/(2n)$ for heterodyne ([berry99](sources.md#berry99)); fixed loss removes Heisenberg scaling ([demkowicz12](sources.md#demkowicz12)). With a phase reference, a phase carries $\tfrac12\log_2 n+O(1)$ bits ([goebel11](sources.md#goebel11)); all encodings together are bounded by the Holevo capacity $g(n)=(n+1)\log_2(n+1)-n\log_2 n$ ([giovannetti04](sources.md#giovannetti04)). Additive analog noise grows as $\sqrt N$ without restoration, and restoration to discrete levels stops it ([sarpeshkar98](sources.md#sarpeshkar98)); all-optical multilevel phase regeneration exists ([kakande11](sources.md#kakande11)). An AI-assisted literature search (2026-12-05) found **no paper that applies these results to optical phase memory in neural or sequence models**; that application is the new part here.

**Model and assumptions.** Token time $\tau=1$ ns, $N$ tokens, $T=N\tau$; $n_0$ photons per stored token; uniform input phase. Error variances (rad$^2$):

- passive storage, read once: $\sigma_A^2=2\pi\Delta\nu T + r\,e^{T/\tau_p}/n_0$;
- loss compensated by an ideal phase-insensitive amplifier (Caves minimum noise): $\sigma_B^2=2\pi\Delta\nu T + T/(2n_0\tau_p) + r/n_0$;
- recurrent analog state read and re-written every token: $\sigma_C^2=N\,(2\pi\Delta\nu\tau + r/n_0 + \sigma_\mathrm{op}^2)$;
- digitised state, $M$ levels, read and snapped every token: exact random walk on $\mathbb Z_M$ with the exact coherent-state phase density.

$r=1/4$ (canonical/adaptive readout, optimistic) or $1/2$ (heterodyne). Bits $I(\sigma)=\log_2 2\pi-h(\text{wrapped normal})$; $I=1$ needs $\sigma\le0.760$ rad, $I=4$ needs $\sigma\le0.0950$ rad. White frequency noise only; no path (fibre or resonator) phase noise; Gaussian phase error except in the digital case.

**Verification.** (1) Monte Carlo at the quadrature level agrees with every formula within 1.4 standard errors (6 cases, $5\times10^4$-$2\times10^5$ trials; e.g. passive, 31 mHz, $\tau_p=0.5$ ms, $n_0=10^4$, 1 ms: 0.01948 rad analytic, $0.01945\pm0.00003$ simulated); the error falls from $2.7\times10^{-4}$ to $2.7\times10^{-6}$ between $10^3$ and $10^6$ trials. The Gaussian phase approximation underestimates the digital symbol-error rate at 60 photons (0.720 vs 0.730 simulated), so the digital model uses the exact phase density (0.730). (2) Limit cases: $\Delta\nu=0$ and no loss gives $1/(2\sqrt n)$; $n\to\infty$ gives $\sqrt{2\pi\Delta\nu t}$; the reference numbers 159 Hz, 79.6 ns / 33.9 µs / 5.13 s / 63.7 s and $Q=1.2\times10^{12}$ are reproduced. (3) Dimensions of every formula checked. (4) More linewidth, loss or tokens never adds bits; more photons never removes them. (5) No result exceeds $g(n)$ or $\tfrac12\log_2(8\pi n/e)$.

**Results.** ![bits](assets/threshold_test1_bits.png) ![map](assets/threshold_test1_map.png) ![digital](assets/threshold_test1_digital.png)

| Target (passive storage, read once) | $10^3$ tokens (1 µs) | $10^6$ tokens (1 ms) |
|---|---|---|
| linewidth for 1 bit / 4 bits ($n\to\infty$) | 92.0 kHz / 1.44 kHz | 92.0 Hz / **1.44 Hz** |
| photon lifetime for 4 bits at $\Delta\nu=0$, $n_0=10^4$ | 170 ns ($Q=2.1\times10^8$) | **170 µs** ($Q=2.1\times10^{11}$) |
| same, $n_0=10^6$ | 95 ns | 95 µs ($Q=1.2\times10^{11}$) |
| with ideal amplification: $n_0\tau_p$ for 4 bits | $5.5\times10^{-5}$ s | 0.055 s |

Ideal technology ($\Delta\nu=0$, no loss): only readout shot noise remains, $I\approx\tfrac12\log_2(8\pi n/e)$: 8.25 bits at $10^4$ photons (1.3 fJ). **Recurrent analog vs digitised refresh** (state read every token): analog loses $\tfrac12\log_2N$ bits; digital refresh is better from $N=2$-4 for $n=10^2$-$10^6$. 4 bits after $10^6$ rewrites need $2.8\times10^7$ photons per token analog (3.5 pJ) and 248 photons digital (0.032 fJ), a factor $1.1\times10^5$. With any operation noise $\sigma_\mathrm{op}\ge10^{-3}$ rad per token, analog cannot hold 4 bits over $10^6$ tokens at any photon number ($N\sigma_\mathrm{op}^2\ge 1>0.0090$); digital needs 245-272 photons.

**Sensitivity (factor 10).** Token time or token count $\times10$: linewidth need $\div10$ (0.144 Hz), lifetime need $\times10$ (1.7 ms). Excess 1/f noise ($\times10$ effective linewidth): 0.144 Hz. Detection efficiency 10 %: lifetime 279 µs, digital 2450 photons, analog $2.8\times10^8$. None of these changes the two verdicts below.

**Verdict.**
1. *Write-once/read-once analog phase memory* has **no physical ban**: node "Continuous phase stores itself" moves from pruned to **waiting for technology**. Needed vs now for 4 bits over $10^6$ tokens: linewidth $\le1.44$ Hz vs 5 mHz off-chip ([matei17](sources.md#matei17); met) and 31 mHz instantaneous on chip (integrated linewidth not met); photon lifetime $\ge170$ µs at $\ge1$ GHz bandwidth vs Q ~$3\times10^{11}$ in bulk CaF2 (~250 µs, but kHz-wide, [savchenkov07](sources.md#savchenkov07)) and 0.091 dB/km hollow-core fibre (~159 µs, 300 km per ms, [petrovich25](sources.md#petrovich25)). The gap is the combination in one device plus path phase stability over 1 ms, which is not modelled.
2. *A recurrent analog state updated every token* **stays pruned**, even with ideal technology: shot noise of each read adds up ($N/(4n)$), and digitised refresh needs about $10^5$ times fewer photons at $10^6$ tokens. This supports H4 and synthesis S2.

**Limits of this test.** White phase noise only; Gaussian readout errors in the analog case; no path phase noise, no dispersion, no nonlinearity; one phase per token; idealised refresh (perfect re-preparation); squeezed or entangled probes not considered (fixed loss limits them to a constant factor).

## Test 2: Squeezing sweep for GKP

**Status: planned, not run.**

- **Sweep:** squeezing (dB) and mesh loss
- **Question:** At which squeezing and loss does the code start to protect?
- **Pass/fail rule:** Reference: ~2.5 dB now, ~8-12 dB needed.
- **Map nodes:** GKP code in optics

## Test 3: Lugiato-Lefever soliton ring, 100-1000 slots, laser noise

**Status: planned, not run.**

- **Sweep:** number of slots; laser phase noise (10 kHz and 1 MHz) plus Langevin noise
- **Question:** Bit errors, drift of the pinned soliton, interference at 100 ps writes.
- **Pass/fail rule:** Reference: Jang 2016, 1 min ~ 1.25e8 round trips.
- **Map nodes:** Pinned Kerr solitons, Native light state as memory

## Test 4: Phase attractors and Z_n under noise

**Status: planned, not run.**

- **Sweep:** pump noise, number of wells n, energy per token
- **Question:** How many wells survive at realistic noise?
- **Pass/fail rule:** Fails if >~10 fJ per token or escape probability >~1e-6 per token.
- **Map nodes:** Discrete phase attractors, Multi-level attractors Z_n, Attractors on a shared reference

## Test 5: Optical bit from two-photon dissipation

**Status: planned, not run.**

- **Sweep:** optical kappa_2 and kappa_2/kappa_1
- **Question:** Where does the bit-flip time start to grow?
- **Pass/fail rule:** Needs kappa_2/2pi ~ 1 MHz at kappa_2/kappa_1 ~ 1e2; microwave reference kappa_2/2pi ~ 2 MHz.
- **Map nodes:** Two-photon dissipation bit, Dissipative stabilisation
