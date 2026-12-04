# Theory: notation and the formulas used

Every number below is recomputed by [`scripts/check_photonic_numbers.py`](../scripts/check_photonic_numbers.py) and asserted by `tests/test_numbers.py`.
Formulas marked *(sim)* were additionally checked by a numerical simulation in [`experiments/`](../experiments/README.md). Source keys point to [sources.md](sources.md).
None of this is peer reviewed.

## 1. Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $\nu_0$ | optical carrier frequency; $c/1550\,\mathrm{nm} = 193.4$ THz | Hz |
| $\Delta\nu$ | Lorentzian full-width-at-half-maximum linewidth of the source | Hz |
| $\varphi(t)$ | optical phase | rad |
| $\sigma(t)$ | RMS phase error after time $t$ | rad |
| $\tau_\mathrm{tok}$ | time per token, taken as 1 ns throughout | s |
| $Q$, $\tau_p$ | resonator quality factor, photon lifetime; $\tau_p = Q/(2\pi\nu_0)$ | -, s |
| $\lambda$, $L$ | recurrent pole $\lvert\lambda\rvert = 1-1/L$; memory length $L$ in tokens | -, tokens |
| $\sigma_\xi$ | per-step noise standard deviation in a state update | state units |
| $N$, $\sigma_\mathrm{ps}$ | mesh size (modes), phase-shifter or splitter error | -, rad |
| $d$, $\mu$ | number of tunable phases, finite-difference step | -, rad |
| $G$ | amplifier power gain | - |
| $n$ | photon number | - |
| $\kappa_1,\kappa_2$ | single- and two-photon loss rates of a cavity mode | s$^{-1}$ |

## 2. Phase diffusion of a laser (limit L1)

**Statement.** For white frequency noise (spontaneous emission), $\varphi(t)$ is a Wiener process with
$$\sigma^2(t) = \langle(\varphi(t)-\varphi(0))^2\rangle = 2\pi\,\Delta\nu\,t, \qquad \big|\langle E(t+\tau)E^*(t)\rangle\big| = e^{-\pi\Delta\nu\,\lvert\tau\rvert}.$$

**Sketch.** A Lorentzian line of FWHM $\Delta\nu$ corresponds to a first-order coherence $e^{-\pi\Delta\nu|\tau|}$. For a Gaussian phase increment of variance $s^2$ the coherence is $e^{-s^2/2}$; equating gives $s^2=2\pi\Delta\nu|\tau|$. Source: Schawlow-Townes linewidth ([rpphot](sources.md#rpphot), an encyclopedia page, not a primary source).

**Check (sim).** `experiments/audit_sims/k5_phase.py`: for $\Delta\nu = 1$ MHz, $\tau = 200$ ns the simulated variance is 1.2623 versus $2\pi\Delta\nu\tau = 1.2566$, and the simulated coherence at 100 ns is 0.7314 versus $e^{-\pi\Delta\nu\tau} = 0.7304$.

**Assumptions.** White frequency noise only (no 1/f, no thermo-refractive noise, no technical noise); $\Delta\nu$ is the Lorentzian FWHM; an integral linewidth measured over a finite window is *not* this quantity. Real curves are therefore worse than the formula at long times. This is why the hero figure is labelled a lower bound.

## 3. Budgets used

**Linewidth budget.** Requiring $\sigma\le\sigma_\mathrm{max}$ up to time $t$:
$$\Delta\nu \le \frac{\sigma_\mathrm{max}^2}{2\pi t}, \qquad t_\times = \frac{\sigma_\mathrm{max}^2}{2\pi\Delta\nu}.$$
- 1 rad after 1 ms: $\Delta\nu \le 1/(2\pi\cdot 10^{-3}\,\mathrm{s}) = 159.155$ Hz (**159 Hz**); for 0.1 rad: 1.592 Hz.
- Free-running 10 kHz laser over $10^6$ tokens of 1 ns (1 ms): $\sigma = 7.93$ rad; 1 MHz: 79.3 rad.
- Per token (1 ns): $\sigma = 1.4\times10^{-5}$ rad at 31 mHz, $5.4\times10^{-3}$ rad at 4.7 kHz. A single stored phase per token is therefore easy; the difficulty is storage over many tokens.
- Other values used in the map: 4.7 kHz after 1 ms gives 5.43 rad; 4.2 kHz gives 5.14 rad; 1.1 kHz gives 2.63 rad; 4.7 kHz after 1 µs gives 0.172 rad and 200 kHz gives 1.12 rad; a Petermann factor of 100 on 10 kHz gives 79.3 rad after 1 ms; a polariton linewidth of 0.5 meV ($1.21\times10^{11}$ Hz) gives 27.6 rad after 1 ns.

**Crossing times used in the hero figure** ($\sigma = 1$ rad):

| Linewidth class | $\Delta\nu$ | $t_\times$ | Source |
|---|---|---|---|
| free-running semiconductor laser (Voigt) | 2 MHz | 79.6 ns | [sun25](sources.md#sun25) |
| microresonator-locked comb line (TFLN) | 4.7 kHz | 33.9 µs | [lv25](sources.md#lv25) |
| chip Brillouin laser, instantaneous | 31 mHz | 5.13 s | [liu25](sources.md#liu25) |
| cryogenic silicon-cavity laser (off-chip) | 2.5 mHz | 63.7 s | [lewis26](sources.md#lewis26) |

For the last two rows the white-noise crossing time is far beyond where technical noise dominates; they are optimistic bounds, not predictions.

**Photon-lifetime budget.** Storing light in a passive resonator for $\tau_p$ needs $Q = 2\pi\nu_0\tau_p$: $Q = 1.215\times10^{12}$ for 1 ms, and $Q = 10^8$ gives only 82.3 ns.

**Delay-line budget.** A delay $t$ needs a length $\ell = c\,t/n_g$: 1 µs is 74.9 m of silicon waveguide ($n_g = 4$, assumed), or 204 m of silica fibre ($n = 1.468$, assumed). At 1 dB/cm the 74.9 m waveguide loses 7495 dB; 200 m at 0.034 dB/m is 6.8 dB, at 2.4 dB/m it is 480 dB.

**Information in a stored phase.** For a phase known to Gaussian spread $s$ on the circle, $I(s) = \log_2 2\pi - h(\text{wrapped normal})$. Six bits need $s \le 0.0238$ rad, hence $\Delta\nu \le 898$ Hz over 100 tokens, 89.8 Hz over 1000 tokens and **0.0898 Hz** over $10^6$ tokens (1 ms). *Correction note:* earlier working notes quoted ~3 kHz, ~300 Hz and ~0.2 Hz for the same three cases; those values cannot be reproduced from the stated formula and are replaced here.

**Thermal drift of a path.** $\Delta\varphi = (2\pi/\lambda)(\mathrm{d}n/\mathrm{d}T)\,\ell\,\Delta T$; with $\mathrm{d}n/\mathrm{d}T = 1.86\times10^{-4}\,\mathrm{K^{-1}}$ (assumed, near the room-temperature literature value, see [komma12](sources.md#komma12)) this is 0.754 rad per kelvin per millimetre of silicon.

## 4. A recurrent state carried in light (K1; E1)

Model: $x_{t+1} = \lambda x_t + \gamma u_t + \xi_t$ with $\xi_t\sim\mathcal N(0,\sigma_\xi^2)$ added **in the state update**, $\lvert\lambda\rvert = 1-1/L$, and the LRU normalisation $\gamma = \sqrt{1-\lvert\lambda\rvert^2}\approx\sqrt{2/L}$.

- Stationary state-noise variance $\sigma_\xi^2/(1-\lvert\lambda\rvert^2)\approx (L/2)\,\sigma_\xi^2$: the variance gain is $L/2$ (amplitude $\sqrt{L/2}$). Bits lost $\approx \tfrac12\log_2(L/2)$: 2.82 bits at $L=100$, 4.48 at $10^3$, 9.47 at $10^6$.
- Signal of one token after lag $L$: amplitude $\gamma\lvert\lambda\rvert^L\approx\sqrt{2/L}\,e^{-1}$. Hence
$$\mathrm{SNR}(L)\approx\frac{2/(e^2L)}{\sigma_\xi^2 L/2}=\frac{4}{e^2\sigma_\xi^2L^2},\qquad L^*\approx\frac{2}{e\,\sigma_\xi}.$$
  $L^* = 14.7$ steps at $\sigma_\xi=0.05$ and 736 steps at $\sigma_\xi = 10^{-3}$ (1/$\sigma$ scaling, not 1/$\sigma^2$).
- At $\lvert\lambda\rvert=1$ there is no stationary regime: $\mathrm{Var}=t\sigma_\xi^2$. Multiplicative phase noise on $\lambda$ reduces coherence as $e^{-k\sigma^2/2}$ at lag $k$. A static detuning $\epsilon$ gives a phase error $k\epsilon$ that grows linearly, is deterministic, and can be calibrated.

**Assumptions.** Noise enters the *state update*; if it enters with the input before normalisation, the SNR does not degrade by $L/2$ (the simulation shows exactly a factor $L/2$ between the two cases). Scalar linear recurrence; Mamba has an input-dependent pole, so no fixed $\lvert\lambda\rvert$ exists. *(sim: `k1_recurrence.py`)*

## 5. Photonic mesh error and optical Fourier transform (K2, K3; E1, E2)

- Static splitter-error model of a rectangular (Clements-type) MZI mesh, as quoted from [hamerly22](sources.md#hamerly22): uncorrected error $E_0=\sqrt{2N}\,\sigma_\mathrm{ps}$; error after local self-configuration $E_c=\tfrac23 N\sigma_\mathrm{ps}^2$. For $N=32$: $\sigma_\mathrm{ps}=0.05$ rad gives $E_0=0.400$, $E_c=0.0533$; $\sigma_\mathrm{ps}=0.02$ rad gives $E_0=0.160$, $E_c=0.00853$.
- "Effective bits" from $E_c=0.0533$ depend on convention: $\log_2(1/E_c)=4.23$; $(-20\log_{10}E_c-1.76)/6.02=3.94$. This is a **static error of one chip**, not noise on every pass; hardware-aware training absorbs part of it. It must not be compared directly with quantisation bits. Reaching 8-bit-like accuracy ($2^{-8}$) from $E_c=0.0533$ is a factor 13.7. *(sim: `k2_mesh.py`, recorded output)*: at $\sigma_\mathrm{ps}=0.05$ and $N=8,16,32$ the simulated uncorrected error is 0.183, 0.261, 0.372 against $\sqrt{2N}\sigma=0.200, 0.283, 0.400$; after global re-optimisation of all phases (an upper bound on what self-configuration can reach) the simulated residual is 0.000, 0.0084, 0.0244 against $\tfrac23N\sigma^2=0.0133, 0.0267, 0.0533$, so the quoted $E_c$ is conservative in this simulation. The noiseless fit at $N=32$ is not exact (error $3\times10^{-2}$), so the $N=32$ numbers carry that optimiser limitation.
- Output error of an optical DFT depends on the implementation *(sim: `k3_dft.py`, `k3_mesh_dft.py`)*: a unitary DFT with phase noise on its inputs gives $\approx\sigma$ independent of $N$; a butterfly FFT gives $\sigma\sqrt{\log_2N}$ (0.0447 for $N=32$, $\sigma=0.02$); a DFT built on a Clements mesh (depth $N$) gives $\approx\sigma\sqrt N$ (0.113 predicted, 0.111 simulated at $N=32$).
- A causal FFT convolution needs zero padding to $\ge 2N-1$ (leak $\sim10^{-16}$ with ideal transforms, 0.317 without padding); with a noisy butterfly the causality is broken at the noise level: the leak of future inputs is $\approx1.8\,\sigma$ (0.009, 0.037, 0.092 at $\sigma = 0.005, 0.02, 0.05$ rad).

## 6. Zeroth-order training on a noisy oracle (K4; E3)

For a two-sided estimator with Rademacher or Gaussian directions and step $\mu$, $d$ phases and readout noise $\sigma$:
$$\mathbb E\lVert\hat g-g\rVert^2\approx(d-1)\lVert g\rVert^2+\frac{d\sigma^2}{2\mu^2}.$$
The first term exists **even without noise**, so about $d$ query pairs per step are always needed. Averaging $K$ pairs to reach relative error $\le1$ needs $K\ge(d-1)+d\sigma^2/(2\mu^2\lVert g\rVert^2)$: for $d=1024$ this is 1023, 1074, 1535, 6143 pairs for $(\mu\lVert g\rVert/\sigma)^2=\infty,10,1,0.1$. *(sim: `k4_spsa.py`)*

E3 step size *(sim: `e3_mu_noise.py`)*: for a 32x32 mesh the relative output change from a Gaussian phase perturbation of size $\mu$ on all phases is about $\mu\sqrt{2N}$ (predicted $8.0\times10^{-4}$ at $\mu=10^{-4}$; simulated $5.5\times10^{-4}$). With 1 % readout noise, a step of $10^{-4}$ rad makes one finite difference about 26 times noisier than the signal, an extra query factor of about 660; a step of $10^{-2}$ rad removes this (factor ~0.1).

## 7. Quantum limits on amplification and phase

- Phase-insensitive linear amplifier of gain $G$ adds at least $\tfrac12\lvert1-1/G\rvert$ quanta referred to the input: 0.495 at $G=100$, tending to $\tfrac12$ ([caves82](sources.md#caves82), [caves12](sources.md#caves12)). A phase-sensitive amplifier can be noiseless in one quadrature.
- Number-phase uncertainty of a coherent state: $\Delta\varphi\approx1/(2\sqrt n)$, so $\Delta\varphi=0.03$ rad needs $n\ge278$ photons, i.e. $278\,h\nu_0\approx36$ aJ ($0.036$ fJ). *Correction note:* earlier working notes quoted "10-40 fJ" for this case; the arithmetic gives attojoules for the photons alone, so that figure (which may include conversion and detection overhead) is not reproduced and is not used.
- Landauer: $k_BT\ln2 = 2.87\times10^{-21}$ J at 300 K; it does not constrain the schemes considered ([berut12](sources.md#berut12) is an experimental test, not a derivation).

## 8. Discrete attractor stability (DOPO binary phase)

Normal form of a degenerate parametric oscillator above threshold, pump ratio $p>1$, slowly varying amplitude $z$: $\dot z=(p-1)z-\lvert z\rvert^2z$ with noise. Stable states $z=\pm\sqrt{p-1}$ (phase 0 or $\pi$). For the bistable quadrature $x$: $U(x)=-\tfrac{p-1}{2}x^2+\tfrac14x^4$, barrier $\Delta U=(p-1)^2/4$. With noise intensity $D$ (so $\mathrm dx=-U'\mathrm dt+\sqrt{2D}\,\mathrm dW$), the Kramers escape rate scales as $e^{-\Delta U/D}$. Requiring an escape probability $\le\varepsilon$ per token:
$$\frac{(p-1)^2}{4D}\;\ge\;\ln\frac1\varepsilon,\qquad \ln 10^6 = 13.8.$$
The orthogonal quadrature is damped, so the continuous phase component does not diffuse; this is why the bit is stable while a free phase is not. For $Z_n$ the wells are spaced $2\pi/n$ and the barrier shrinks as $n$ grows; no closed form is derived here (planned test 4).

**Assumptions.** Classical Langevin treatment; Kramers prefactor and the time per token are omitted (so this is a screening criterion, not a rate prediction); Kramers' theory itself is quoted without a source in sources.md (**unverified citation**). Pump noise couples into all oscillators when a common pump is shared (node "attractors on a shared reference").

## 9. Other relations used

- Slow-mode parking (simplified, unverified): $\sigma_\varphi^2\approx n_\mathrm{th}\Gamma t/(2N)$. With $n_\mathrm{th}=2.6\times10^6$ and $\Gamma=0.151\,\mathrm{s^{-1}}$, $t=1$ ms: $N=196$ phonons for 1 rad, $1.96\times10^4$ for 0.1 rad. The formula ignores frequency drift, amplitude decay and readout noise.
- Thermal phonons of a 10 GHz mode at 300 K: $n_\mathrm{th}=1/(e^{h\nu/k_BT}-1)=625$.
- Squeezing: a variance ratio $10^{-s/10}$ relative to vacuum: 2.5 dB gives 0.56, 10 dB gives 0.10.
- Soliton ring access: period $=N_\mathrm{slots}\times100$ ps; $10^3$ slots is 100 ns (20.7 m of glass, $n=1.45$ assumed); $1.25\times10^8$ round trips in 1 min at 480 ns per round trip.
- Phase-change cells: $1.4\times10^8$ cycles at one write per nanosecond is 0.14 s of life.
- Company-reported 32x32 tile: $2\cdot32^2\cdot600\,\mathrm{MHz}=1.23\times10^{12}$ operations per second (our arithmetic; the claim itself is unverified).

## 10. Threshold relations for the five planned tests

| Test | Relation to evaluate | Pass/fail quantity |
|---|---|---|
| 1. Analog phase memory, ideal technology | $\Delta\nu_\mathrm{max}=\sigma^2/(2\pi t)$; $Q=2\pi\nu_0\tau_p$; $\ell=ct/n_g$; plus readout shot noise (not yet modelled) | whether any $\Delta\nu$, storage loss and readout noise allow $\sigma\le\sigma_\mathrm{max}$ for $N$ tokens |
| 2. GKP squeezing | variance ratio $10^{-s/10}$ versus mesh loss | squeezing at which a logical error rate starts to fall (needs ~8-12 dB; ~2.5 dB now) |
| 3. Soliton ring | period $=N\times100$ ps; Lugiato-Lefever equation with Langevin and laser phase noise | bit-error and drift per round trip over $\sim10^8$ round trips |
| 4. Attractors, $Z_n$ | $(p-1)^2/(4D)\ge\ln(1/\varepsilon)$ | wells surviving at the pump noise implied by $\le10$ fJ per token |
| 5. Two-photon dissipation | $\kappa_2/\kappa_1$ and $\kappa_2/2\pi\approx1$ MHz; passive $Q=10^8$ gives 82.3 ns | $\kappa_2$ at which the bit-flip time starts to grow |
