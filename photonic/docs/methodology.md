# Methodology: how the research map was built and why

This document records the reasoning behind the work, not only its results: why the question was asked, how candidate ideas were generated and screened, which rules decided between keeping and dropping an idea, how three syntheses were formed, and a dated log of the main decisions. The data source of truth is [`data/photonic_map.json`](../data/photonic_map.json) (per-node reasons and sources, rendered in [map.md](map.md)) and [excluded.md](excluded.md). Dates come from the commit log, from the run records, or from notes; where only the month is known the entry says "Dec 2026". Entries resting on notes without preserved raw files are marked **(notes)**.

## 1. Why this question

1. **The software prototype.** From 2026-03-30 the WFR prototype modelled information as wave phase: tokens and positions become phases, and resonance replaces attention. Experiments through April 2026 and local scale and ablation checks in November 2026 are summarised in [history.md](history.md).
2. **Closure.** The November checks showed that the parts that worked behave like known state-space layers (phase rotation like S4D/LRU diagonal state, fast weights like DeltaNet). On 2026-11-25 the software model was closed as a new architecture **(notes; the preserved run files support the numbers in history.md, not the decision itself)**. On 2026-12-04 an external audit corrected the repository's headline claims.
3. **What remained open.** Phase in software is a representation choice and adds nothing that known layers do not provide. Physical optical phase is a different resource: linear algebra in light is fast and cheap per operation, but a phase is subject to physical noise. So the question became: *can the phase of light carry information for AI, and what physics limits it?* The map is the attempt to answer that systematically, with the limits stated first.

## 2. How the map was built

**Structure.** One root question → three lines (short computations; memory in phase; noise as a resource) → candidate ideas under each line → fundamental limits that apply to every line → three syntheses → working hypothesis v0.1. The figure is [map.png](map.png).

![Divergence, screening, and convergence](assets/reasoning_hourglass.png)

*Left to right: divergence, screening, convergence. The central question branches into three lines and their candidate ideas. Screening then applies the gates: a fundamental physics or mathematics ban prunes an idea; immature technology is kept as waiting for technology; other ideas need a check or a new theory, or are already alive. Ideas that pass are brought together as S1 (short computations in light), S2 (long-lived state outside the continuous phase) and S3 (noise-tolerant layers), and those three are working hypothesis v0.1. Counts and colours are read from [`data/photonic_map.json`](../data/photonic_map.json).*

**Three modes of idea generation.**

| Mode | Meaning | Example on the map |
|---|---|---|
| Combination of existing ideas | assemble something from components that already exist | attractors pumped from one shared comb (`combo`) |
| Extension of a known idea | push an existing technology to a new regime | pinned Kerr solitons as a slot memory (`soliton`); multi-level attractors $Z_n$ (`zn`) |
| New theory | something that needs a theory that does not yet exist | a classical analogue of the GKP code for a phase (`gkp_c`) |

The mode of each idea was recorded as a type tag in the working notes. It was not carried into `photonic_map.json`, so it is not shown per node here.

**Statuses.** Every idea gets exactly one status at the screening checks:

| Status | Definition |
|---|---|
| alive | works, or is confirmed as a component |
| needs check | physics allows it; a calculation, simulation or experiment is needed (the cheapest check is named) |
| needs new theory | no theory exists yet |
| waiting for technology | physics allows it, but the needed device parameter does not exist today; the needed value, the current value and the gap are stated |
| pruned | contradicts physics or mathematics (see §3 for the one flagged exception); kept on the map with its reason so it is not revisited without new evidence |
| limit | a fundamental limit, not an idea; it sets a cost and cannot be bypassed |
| synthesis | a node combining the ideas that passed screening |
| draft | the working hypothesis of the current version (v0.1) |

A separate evidence rating (5 established, 4 shown in the lab, 3 theory with partial evidence, 2 speculation, 1 fringe) exists only for seven nodes from the literature pass on unconventional physics; it is independent of status. Ideas that violate a known law outright are not on the map; they are listed with the law in [excluded.md](excluded.md).

## 3. Decision rules and why

1. **Check prior art and mathematical feasibility before building anything.** Reason: the WFR software work spent months before the audit showed that its mechanisms were already covered by known layers. Screening is cheap; building is not.
2. **Do not re-verify results that better-resourced groups have already established.** Such results (for example, optical matrix-vector chips running ResNet and BERT) are used as given, with citation, and the project's effort goes to the open gaps.
3. **Prune only for a fundamental physical or mathematical bound** (or because the idea is already done by others). Reason: "large, expensive, or worse than today's numbers" is not a kill; early machines lost to the cart. One idea, the digital WFR core (`cut_core`), is pruned for lack of novelty instead; this is flagged in its node and listed under Limitations in the [README](../README.md#9-limitations).
4. **An idea blocked only by current technology stays as "waiting for technology" and the gap is quantified** (needed value, current value, ratio; [assumptions.md](assumptions.md)). Reason: a hard kill must come from a law, otherwise the map would drop exactly the ideas that a technology curve could rescue.
5. **Threshold tests sweep technology parameters** (linewidth, loss, squeezing, slot count, pump energy). Reason: if an idea fails even with ideal parameters, that is a real kill; if it works beyond some value, that value is the concrete "needed" number. Six tests are listed; tests 1 and 2 have been run as simulations and tests 3-6 are planned ([threshold-tests.md](threshold-tests.md)).
6. **Every claim is sourced and dated.** Identifiers were checked against Crossref and arXiv on 2026-12-04; unverified items are marked as such ([sources.md](sources.md)). Numbers are recomputed by a script and asserted by tests; where the recomputation contradicted a working note, the note was corrected and the correction recorded ([theory.md](theory.md)).
7. **Pruned branches are never deleted.** They stay with the reason, to avoid circling back to them.

## 4. The three syntheses

| Synthesis | What was taken | Why | Pruned or limit nodes that motivated it |
|---|---|---|---|
| **S1: short computations in light** | Optical matrix-vector product (`mvm`, alive); the three designs E1 (32x32 tile against LRU/Mamba baselines), E2 (optical Fourier transform replacing most attention) and E3 (zeroth-order training through a noisy oracle), all *needs check* | Within one optical pass the phase lives for picoseconds, so diffusion does not accumulate; deployed chips already do this ([ahmed25](sources.md#ahmed25), [pace25](sources.md#pace25)) | `cut_core` (a new digital core is not novel, so light is used as a *component* rather than as a new architecture); `lim_q` (amplifier noise and conversion set the cost, so passes must stay short); `lim_diff` |
| **S2: long-lived state outside the continuous phase** | Discrete coordinates restored by dynamics: pinned Kerr solitons (`soliton`), bistable nanoresonators (`bistab`), phase attractors and $Z_n$ (`attr`, `zn`), two-photon dissipation and the polariton winding number (`exo_dpd`, `exo_wind`, waiting for technology), a shared reference (`ref`); a differential phase for tens to hundreds of tokens (`diff`) | A free phase diffuses; a discrete coordinate with a restoring force does not accumulate noise. This is hypothesis H5 | `lim_diff` and `cut_free` (a quantity with no restoring force diffuses: 7.9 rad for 10 kHz and 79 rad for 1 MHz over $10^6$ tokens); `cut_pol` (free polariton phase is a Goldstone mode); `cut_comb` (a comb is a clock, not a store); `cut_rot` and `cut_kur` (capacity ceilings of linear and oscillator associative memories); `cut_ptc` (a time crystal amplifies, it does not store); `cut_mag`, `cut_ep` (no mechanism that lowers the noise floor; Petermann noise); `lim_trn` (thermal drift limits differential schemes) |
| **S3: noise-tolerant layers** | Training with the hardware noise (`hwa`, alive), noise as a sampler (`sampler`, alive), a layer designed for multiplicative phase noise (`noisy_ssm`, needs check) | Noise cannot be removed (`lim_q`, `lim_diff`, `lim_trn`), so the model should contain it instead of fighting it; this is the cheapest synthesis to test and is hypothesis H12 | `cut_sr` (stochastic resonance does not keep memory: it shortens retention); `cut_ep`; the three limits |

Working hypothesis v0.1 (draft): light computes fast (S1); long-lived state sits in something discrete (S2); layers tolerate noise (S3). The hypotheses with falsifiers are in [hypotheses.md](hypotheses.md).

## 5. Decision log

Per-node screening dates were not recorded; all map statuses date from the map build, which carries the update stamp 2026-12-04, so those rows say "Dec 2026".

| Date | Decision | Reason | Evidence |
|---|---|---|---|
| 2026-03-30 | Start the WFR software prototype (information as wave phase, resonance instead of attention) | Initial idea | [history.md](history.md) (commit log) |
| 2026-11-24 | Run scale and ablation checks locally (3 runs) | Test the prototype beyond the small April experiments | [run records](../../legacy/scale-runs-2026-11/README.md) |
| 2026-11-25 | Close WFR as a new architecture | The working parts match S4D/LRU and DeltaNet-type mechanisms; no gain beyond them | **(notes)**; node `cut_core`; [history.md](history.md) |
| 2026-12-04 | Correct the repository's headline claims after an external audit | Audit scripts showed that the "constant memory", float-precision and parity claims did not hold as stated | [history.md](history.md), [experiments/legacy_audit](../experiments/README.md) |
| Dec 2026 | Ask the physical question and build the research map from one root question | Phase in software adds nothing; physical phase is a different resource | §1 above |
| Dec 2026 | Prune `cut_free`: a continuous phase cannot store itself | Wiener-process diffusion, $\sigma=\sqrt{2\pi\Delta\nu t}$; kept open only as threshold test 1 with ideal technology | [theory.md §2](theory.md), [rpphot](sources.md#rpphot), [liu25](sources.md#liu25) |
| Dec 2026 | Keep the diffusion law as a *limit* (`lim_diff`), not an idea | It cannot be bypassed, only referenced, narrowed or pinned to an attractor | [map.md](map.md) |
| Dec 2026 | Prune `cut_pol` (free polariton phase as a bit) | Goldstone mode with no restoring force; coherence ~150 ps measured. The winding number (`exo_wind`) is kept as a separate discrete bit | [love08](sources.md#love08), [song25](sources.md#song25), [yao23](sources.md#yao23) |
| Dec 2026 | Prune `cut_rot` (rotation adds capacity) and `cut_kur` (Kuramoto memory as unbounded context) | Capacity ceiling of a $d\times d$ linear associative memory (mathematical); oscillator associative memory holds few patterns. No primary source recorded for these two | [map.md](map.md) |
| Dec 2026 | Prune `cut_comb` (comb alone as memory) | A comb is a shared clock; a local phase is not stored by it. It stays as a reference (`ref`) | [zhou26](sources.md#zhou26) |
| Dec 2026 | Prune `cut_ptc` (photonic time crystals as memory) | An amplifier of one unstable Floquet mode; does not fix a phase | [moussa23](sources.md#moussa23), [xiong25](sources.md#xiong25) |
| Dec 2026 | Prune `cut_mag` (magnetic field or topology cleans laser phase) | No evidence of lowering noise below the spontaneous-emission and thermo-refractive floors; isolators stay as components | [wu26](sources.md#wu26), [sun25](sources.md#sun25) |
| Dec 2026 | Prune `cut_ep` (exceptional points as stable elements) | Noise diverges beyond the Petermann factor | [zheng25](sources.md#zheng25), [loughlin23](sources.md#loughlin23) |
| Dec 2026 | Prune `cut_sr` (stochastic resonance keeps memory) | Inferred from the mechanism: noise speeds escape from wells and shortens retention | [kostner21](sources.md#kostner21) |
| Dec 2026 | Keep `exo_dpd`, `exo_wind`, GKP in optics and rare-earth crystals as *waiting for technology* | Physics allows each; the gap is stated (for example optical $\kappa_2$ not shown; ~2.5 dB squeezing against 8-12 dB; 1 MHz against GHz bandwidth) | [assumptions.md](assumptions.md), [marquet24](sources.md#marquet24), [konno24](sources.md#konno24), [ma21](sources.md#ma21) |
| Dec 2026 (audit of E1-E3 designs: 2026-12-04) | Correct the designs: E3 finite-difference step $10^{-2}$ rad, not $10^{-4}$; E2 needs padding to $\ge2N-1$ and a noisy DFT leaks future tokens; E1's $L/2$ noise gain applies only if the state update is optical | Simulations K1-K5 and the E3 step check | [experiments/README.md](../experiments/README.md), [theory.md §4-6](theory.md) |
| Dec 2026 | Replace working-note numbers that could not be reproduced (6-bit linewidth budgets; 10-40 fJ for 0.03 rad) | Recomputed: 898 / 89.8 / 0.0898 Hz; about 0.036 fJ | [theory.md](theory.md) correction notes |
| Dec 2026 | Flag `cut_core` as a pruning exception | Pruned for lack of novelty, not for a physics or math ban | node `cut_core`; [README](../README.md#9-limitations) |
| Dec 2026 | Lead with phase error against storage time as the main figure | It states the central limit in one picture, with only sourced linewidths | [hero figure](assets/hero_phase_diffusion.png); [theory.md §2-3](theory.md) |
