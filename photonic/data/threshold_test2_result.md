**Status: run (2026-12-11).** Script: [`scripts/threshold_test2_optical_regeneration.py`](../scripts/threshold_test2_optical_regeneration.py) (numpy, seed 20261211; `--recompute` reruns the sweeps into [`data/threshold_test2_thresholds.json`](../data/threshold_test2_thresholds.json) and [`data/threshold_test2_sensitivity.json`](../data/threshold_test2_sensitivity.json), otherwise the figures are drawn from those files); checks: [`tests/test_threshold_test2.py`](../tests/test_threshold_test2.py). Simulation, not a measurement. Test 1 found that digitised refresh beats a recurrent analog phase by about $10^5$ in photons for coherent states; this test asks whether the refresh can be done in the optical domain, without a read-out.

**Question.** Can an all-optical $M$-level phase regenerator (phase-sensitive amplifier with a conjugated harmonic) hold $\log_2 M$ bits ($M=2,4,8,16$) through $N=10^3$-$10^6$ cascaded refresh steps, at what photon and energy cost, and is any failure a physical ban or a technology gap?

**Prior art (not re-derived, only reproduced).** From one AI-assisted literature search with live web access (2026-12-11); identifiers checked against Crossref, numbers not re-read in full text.
- The regenerator map is published: $|A_\mathrm{out}|e^{i\varphi_\mathrm{out}}=e^{i\varphi}+m\,e^{-i(M-1)\varphi}$ ([kakande11](sources.md#kakande11); printed in [kakande12ofc](sources.md#kakande12ofc)), with output power $1+m^2+2m\cos M\varphi$ and flat steps at $m=1/(M-1)$ ([sorokina13](sources.md#sorokina13)). $M=2$ is [slavik10](sources.md#slavik10).
- Highest $M$ demonstrated: data signals up to $M=4$ (QPSK at 56 Gbaud, [kakande11ofc](sources.md#kakande11ofc)); a 6-level staircase on low-bandwidth test signals ([kakande11](sources.md#kakande11)). $M=8$ only in simulation ([hesketh13](sources.md#hesketh13); [kakande12ofc](sources.md#kakande12ofc)). $M=16$: not found.
- Cascades: $M=2$ PSA repeaters over 5400 km in a recirculating loop ([umeki13](sources.md#umeki13)); binary phase memory in degenerate optical parametric oscillator rings is established ([marandi14](sources.md#marandi14), [mcmahon16](sources.md#mcmahon16), [inagaki16](sources.md#inagaki16)). Numerical cascades of 1-20 multilevel regenerators ([sorokina13](sources.md#sorokina13)).
- Not found: a derived limit on how many $M>2$ quantizers can be cascaded (quantum or classical); use of an $M$-level optical quantizer as the refresh of a recurrent optical memory; an $M>2$ parametric oscillator holding a chosen phase for many round trips; a wall-plug energy per regenerated bit. The cascade thresholds below are the new part of this test.

**Model and assumptions.** One step $=\tau=1$ ns (as Test 1). Field normalised to amplitude 1, $n$ photons per symbol. Before each regeneration, semiclassical (Wigner) noise: $E\to E\,e^{i\delta}+w/\sqrt n$, $\delta\sim\mathcal N(0,2\pi\Delta\nu\tau)$ ($\Delta\nu$: relative linewidth between signal and pump reference), $w$ complex Gaussian with variance $\nu/4$ per quadrature. $\nu=1$ is one vacuum unit per step, the same per-step noise as the ideal read-and-snap of Test 1 ($r=1/4$), so the comparison is like for like. Regenerator $E\to E+m\,e^{i\phi_0}H_{M-1}(E)$ followed by an ideal amplitude clamp, with two harmonic variants:
- *raw* (published form): $H=(E^*)^{M-1}$, amplitude $\propto|E|^{M-1}$, so amplitude noise changes the effective $m$ (AM-to-PM conversion);
- *pre-limited* (ideal technology): harmonic generated from an amplitude-clamped copy, $H=|E|\,e^{-i(M-1)\arg E}$.

Pump phase jitter $\phi_0\sim\mathcal N(0,\sigma_p^2)$ per step. Level statistics: exact transfer matrix of the full chain ($M$ basins times an offset grid, noise integrated on a fine polar grid so that tails are weighted exactly), block-diagonalised by a DFT over levels and raised to the power $N$. Success criterion as Test 1: mutual information $I\ge\log_2M-0.01$ bits after $N$ steps. $m$ is scanned over $0.4$-$1.4\,m^\ast$, $m^\ast=1/(M-1)$.

Two analytic facts used below (derived from the published map, checked numerically):
- slope at a level $g'(0)=(1-m(M-1))/(1+m)$, zero at $m^\ast$; basin edges $\varphi=\pi/M$ are unstable fixed points;
- with a fixed linear gain $1/(1+m)$ instead of a clamp, $d|E_\mathrm{out}|/d|E_\mathrm{in}|=(1+m(M-1))/(1+m)=2(M-1)/M$ at $m^\ast$: 1 for $M=2$, 1.5 for $M=4$, 1.875 for $M=16$. For $M>2$ the amplitude runs away unless it is clamped, so a separate amplitude regenerator (or saturation) is required.

**Reproduction of a published experiment.** [kakande11ofc](sources.md#kakande11ofc), Table 1 (QPSK, HNLF phase-sensitive amplifier; values as reported by the literature search, PDF not opened). One pass of the two-wave map with Gaussian input noise of the measured variances; the clean-signal case C (0.0023 rad$^2$ in and out) is used as a receiver floor.

| Case | measured phase var. in → out (rad$^2$) | model out, $m=0.25 / 1/3 / 0.5$ | measured amp. var. out | model amp. out |
|---|---|---|---|---|
| A, 10 Gbaud, phase noise | 0.0258 → **0.0042** | 0.0044 / 0.0029 / 0.0046 | **0.0163** | 0.0132 / 0.0156 / 0.0200 |
| D, 56 Gbaud, phase noise | 0.0206 → **0.0064** | 0.0040 / 0.0030 / 0.0047 | **0.0368** | 0.028 / 0.033 / 0.041 |
| B, 10 Gbaud, phase + amplitude | 0.0165 → **0.0048** | 0.0039 / 0.0034 / 0.0051 | **0.0108** | 0.067 / 0.077 / 0.096 |
| C, 56 Gbaud, clean | 0.0023 → 0.0023 | 0.0023 (floor, fitted) | 0.0257 | 0.029 / 0.033 / 0.041 |

![reproduction](assets/threshold_test2_reproduction.png)

Phase: cases A and B are bracketed for $m\in[0.25,0.5]$ (the published operating range); at 56 Gbaud (case D) the ideal map is optimistic by a factor 1.4-2.1. Amplitude: cases A, C and D agree within 20-60 %, but **case B fails by a factor 6-9**: the experiment reduces amplitude noise (pump saturation), while the two-wave map amplifies it. The map therefore describes the phase staircase, not the amplitude dynamics; this is why the threshold model uses an explicit amplitude clamp and states it as a required technology.

**Consistency checks.** (1) Exact chain vs direct Monte Carlo of the complex-field cascade (40 000 trials): symbol-error rate after $N$ steps 0.1943 vs $0.1903\pm0.0020$ ($M=8$, raw, $n=30$, $N=200$), 0.1649 vs $0.1665\pm0.0019$ ($M=4$, $n=6$, $N=100$), and an $M=16$ pre-limited case; all within 4 standard errors. Like Test 1, this checks one model against a simulation of the same model. An earlier lumped random-walk shortcut overestimated errors by 20-35 % because it ignored fast re-crossings after a jump; it was replaced by the exact chain. (2) Limit cases: $m\to0$ gives the identity map; $M=2$, $m=1$ is an exact binary snap, its per-step error equals $Q(2\sqrt n)$ within 3 %, and its threshold equals the Test 1 snap threshold (9.11 vs 9.11 photons at $N=10^6$). (3) The read-and-snap reference reproduces Test 1: 248.3 photons for 4 bits after $10^6$ steps. (4) Steady-state residual phase for $m\neq m^\ast$ matches the linearised result $s^2v/(1-s^2)$ within 5 % (pre-limited); the raw harmonic exceeds it, as expected from AM-to-PM conversion. (5) Amplitude ripple stays within $1\pm m$; amplitude runaway without a clamp is reproduced. (6) Results depend only on $n/\nu$. (7) Grid refinement changes the per-step error by less than 5 %; more photons never increase errors; the optical quantizer never beats the ideal snap with the same noise. (8) Units: $h\nu=1.28\times10^{-19}$ J at 1550 nm.

**Results: ideal technology** ($\Delta\nu=0$, $\sigma_p=0$, $\nu=1$, ideal clamp). Photons per symbol for $I\ge\log_2M-0.01$, best $m$ in the scanned range:

| $M$ (bits) | $N$ | read-and-snap (Test 1) | optical, pre-limited | optical, raw harmonic | best $m/m^\ast$ (pre-limited / raw) |
|---|---|---|---|---|---|
| 2 (1) | $10^3$ / $10^6$ | 5.7 / 9.1 | 5.7 / 9.1 | 5.7 / 9.1 | 1 / 1 |
| 4 (2) | $10^3$ / $10^6$ | 12.2 / 18.9 | 12.9 / 20.0 | 14.6 / 22.4 | 1.2-1.3 / 1.3 |
| 8 (3) | $10^3$ / $10^6$ | 41.8 / 64.8 | 49.0 / 75.7 | 67.2 / 102 | 1.3 / 1.0 |
| 16 (4) | $10^3$ / $10^6$ | 161 / 248 | 198 / 308 | 309 / 475 | 1.3-1.4 / 0.8 |

![photons](assets/threshold_test2_photons.png) ![transfer](assets/threshold_test2_transfer.png)

The optical quantizer holds every $M$ up to 16 over $10^6$ steps in this model; at $N=10^6$ the soft staircase costs 1.06-1.24 times (pre-limited) or 1.19-1.91 times (raw) the photons of an ideal snap. Photon cost grows only logarithmically with $N$ (the error per step must fall as $1/N$), as for digital refresh in Test 1. The best $m$ for the pre-limited harmonic lies at the upper end of the scan (1.3-1.4 $m^\ast$): a slightly negative slope at the level is better than a flat step, and the true optimum may lie a little higher. For the raw harmonic at $M=16$ the regenerator overshoots into the next level once $|E|$ exceeds 1.10-1.15, and the level becomes locally unstable ($g'<-1$) once $|E|>1.056$, i.e. $|E|^{14}>15/7$; this is why it needs more photons and a smaller $m$.

**Energy per step.** Signal light at $M=16$, $N=10^6$: 308 photons = 0.039 fJ (raw harmonic 0.061 fJ; Test 1 snap 0.032 fJ). The pump, not the signal, sets the cost. Published optical pump energies (launch power divided by symbol or bit rate, not wall-plug; all $M\le4$): 0.94 pJ/symbol (SOA phase-sensitive amplifier, [bottrill16](sources.md#bottrill16); electrical power not given), 8.9 pJ/symbol (HNLF, 0.5 W of pumps at 56 Gbaud, [kakande11ofc](sources.md#kakande11ofc)), 50 pJ/bit (2 W at 40 Gbit/s, [slavik10](sources.md#slavik10)). Electronic comparison: coherent DSP and FEC blocks about 12.5 pJ/bit (5 W at 400 Gbit/s in 22 nm CMOS, [dsp400g](sources.md#dsp400g); our division); an ADC alone at a Walden figure of merit of 1-10 fJ per conversion step ([murmann_adc](sources.md#murmann_adc)) costs 16-160 fJ per 4-bit sample (our arithmetic). Optical pump energy today is $2.4\times10^4$-$2.3\times10^5$ times the signal floor, comparable to coherent DSP, and 6-560 times an ADC-only electronic read. No register or SRAM write energy was found, and none is used.

![energy](assets/threshold_test2_energy.png)

**Sensitivity** (pre-limited harmonic, $m=1.2\,m^\ast$ for $M=4$ and $1.3\,m^\ast$ for $M=16$, $N=10^6$, photons needed).

| perturbation | $M=4$ | $M=16$ |
|---|---|---|
| none | 20.0 | 308 |
| relative linewidth 10 kHz / 100 kHz / 1 MHz | 20.0 / 20.5 / 31.3 | 334 / 1265 / **unreachable** |
| pump phase jitter 0.1 / 0.2 / 0.4 rad per step | 21.0 / 25.1 / 203 | 328 / 408 / 1858 |
| added noise $\nu$ (vacuum units per step) | $\propto\nu$ | $\propto\nu$ |

At 1 GHz steps, $M=16$ needs a signal-pump relative linewidth below about $10^5$ Hz (photon need already four times the ideal at 100 kHz, unreachable at 1 MHz), because phase diffusion of $2\pi\Delta\nu\tau$ per step cannot be beaten by photons. $M=4$ tolerates about 1 MHz. The linewidth limit scales inversely with the step time.

**Verdict.**
1. **No fundamental physics or mathematics ban was found** for all-optical $M$-level refresh up to $M=16$ over $10^6$ steps within this model: with ideal technology it needs 1.2-1.9 times the photons of the ideal read-and-snap of Test 1 (308-475 vs 248 photons, about 0.04-0.06 fJ of signal light for 4 bits). New node "Digital phase memory with all-optical regeneration": **waiting for technology**.
2. Gaps, needed vs demonstrated:
   - *levels:* a conjugated 15th-order harmonic for $M=16$, versus data regeneration only up to $M=4$ and a 6-level test staircase; harmonic conversion efficiency falls steeply with order ([kakande12ofc](sources.md#kakande12ofc));
   - *amplitude:* an amplitude clamp (or a harmonic generated from a clamped copy) at every step for $M>2$, since fixed gain is unstable ($dA'/dA=2(M-1)/M$); with the raw harmonic, $M=16$ fails once the amplitude exceeds nominal by 5.6 % and costs up to 1.9 times more photons;
   - *phase reference:* signal-pump relative linewidth $\lesssim10^5$ Hz at 1 ns steps and pump jitter $\lesssim0.2$ rad per step for $M=16$ (published experiments use comb or injection locking plus a piezo loop);
   - *energy:* pump energy per symbol must fall from 0.94-8.9 pJ (optical, $M\le4$) to below about 16-160 fJ to beat an ADC-only electronic read, a factor 6-560, before wall-plug and pump-laser efficiency are counted.
3. **Possible advantage, unproven (hypothesis).** In a low-loss loop with noiseless phase-sensitive re-amplification ([caves82](sources.md#caves82): one quadrature can be amplified without added noise), the added noise per step is $\nu\approx(1-\eta)/\eta$ rather than one vacuum unit, and the photon need scales exactly with $\nu$; at 1 % loss per step this would be about 100 times below the measure-and-reprepare floor. This depends on the quantum noise of the nonlinear regenerator itself, which this semiclassical model does not include, and it needs a quantum treatment before it can be claimed.
4. For $M=2$ the question is already settled experimentally (phase-sensitive repeaters over 5400 km; binary parametric-oscillator phase memory); nothing new is claimed there.

**Limits of this test.** Semiclassical (truncated Wigner) noise, valid for $n\gg1$; the quantum noise of harmonic generation, amplitude clamping and pump depletion is not modelled. Ideal amplitude clamp. White relative phase noise only; no dispersion, walk-off, self- or cross-phase modulation inside the regenerator. One phase per symbol. The experimental check covers one pass at $M=4$, uses Table 1 values as reported by the literature search (paper not opened in full), and fails for the amplitude dynamics when amplitude noise is present. Energy numbers are optical launch powers. The literature was checked by one AI-assisted search; a second independent pass and full-text reading are required before publication.
