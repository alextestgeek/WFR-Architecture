# Can the phase of light carry information for AI?

**Research map and working hypothesis v0.1 (draft).** Technical report in progress; not peer reviewed.

> **Status.** Everything here is working notes. Literature numbers come from the cited sources and are marked where unverified. Executed simulations are listed separately from planned tests; **threshold tests 1 and 2 have been run as simulations; tests 3-6 are planned**. No hardware was built or measured. See [Limitations](#9-limitations).

**How this relates to the rest of the repository.** This section continues the project; it does not restart it. The WFR software prototype modelled information as wave phase; an audit then showed that its software claims did not hold as stated, which raised the physical question treated here. The dated timeline (just over eight months of commit history) is in **[docs/history.md](docs/history.md)**.

## 1. Abstract

We ask whether the optical phase of light can carry information for machine-learning models, and which physical laws limit it. A literature screen of 39 candidate ideas (11 alive, 12 need a check, 6 wait for technology, 1 needs a new theory, 9 pruned; one node moved after threshold test 1 and one was added after threshold test 2), set against 3 fundamental limits, leads to a working hypothesis: *light computes fast, long-lived state is kept in something discrete, and layers are designed to tolerate noise.* The central quantitative limit is phase diffusion of a laser, $\sigma(t)=\sqrt{2\pi\,\Delta\nu\,t}$: a free phase stays within 1 rad for 80 ns (free-running semiconductor laser, 2 MHz) to 34 µs (4.7 kHz microresonator-locked comb line), and holding it for 1 ms needs $\Delta\nu\le159$ Hz. Under a white-noise model this makes a continuous phase usable for computing (ns to µs) but not for storage (ms and longer). We list the technology assumptions and gaps, give the formulas with derivation sketches, state twelve falsifiable hypotheses, and list six threshold tests. Test 1 (analog phase memory) has been run: write-once storage waits for technology, a recurrent analog state stays pruned. Test 2 (all-optical regeneration) has been run: an $M$-level optical phase regenerator holds 4 bits over $10^6$ steps with 308-475 photons per symbol under ideal technology (248 for an ideal read-and-snap), so digital phase memory with optical refresh waits for technology (harmonic order, amplitude clamp, phase reference, pump energy).

![Phase diffusion versus storage time](docs/assets/hero_phase_diffusion.png)

*Phase error grows as $\sqrt{2\pi\Delta\nu t}$, so for every sourced linewidth class phase is usable for nanosecond-to-microsecond computing and not for millisecond storage; assumes white frequency noise (Lorentzian linewidth); see [theory.md](docs/theory.md).*

## 2. Question

Can the phase of light carry information that an AI model uses, and what physics limits it? Sub-questions: (a) over which time scales does a free optical phase stay usable; (b) which physical states can hold information longer than that; (c) can a model be designed so that the remaining noise is tolerated.

## 3. Method

Why the question was asked, how the map was built, the decision rules and a dated decision log are in **[docs/methodology.md](docs/methodology.md)**. In short:

1. **Candidate ideas.** A wide, deliberately unconstrained set of ideas was collected from the literature and prior notes (39 ideas, 3 line headers and 3 limits: 45 nodes in [`data/photonic_map.json`](data/photonic_map.json)).
2. **Screening checks.** Each idea was checked against known limits and recent experiments and given a status: *alive*, *needs check*, *needs new theory*, *waiting for technology*, *pruned* or *limit*. An idea is pruned only for a fundamental physics or mathematics ban (one flagged exception: the digital WFR core, pruned for lack of novelty). An idea blocked only by technology is kept as *waiting for technology* with a named threshold.
3. **Synthesis.** Surviving ideas are grouped into S1 (short light computations), S2 (long-lived state outside the continuous phase) and S3 (noise-tolerant layers), giving working hypothesis v0.1.
4. **Numerical checks.** Every number is recomputed by [`scripts/check_photonic_numbers.py`](scripts/check_photonic_numbers.py) and asserted by `pytest`. Audit simulations are in [`experiments/`](experiments/README.md).
5. **Sources.** Literature summaries came from an AI search tool and were then checked: each DOI or arXiv identifier was looked up (Crossref, arXiv API, 2026-12-04). That confirms the record exists, not that every claim was re-read; see [docs/sources.md](docs/sources.md) for per-reference caveats.

## 4. Assumptions

Technology parameters used by each idea, with state of the art (source, year), gap factor and a tag (*assumed*, *measured in literature*, *derived*, *unverified*): **[docs/assumptions.md](docs/assumptions.md)**. Examples: a 1 ms memory needs $Q\approx1.2\times10^{12}$ (typical $10^8$: gap $1.2\times10^4$); optical two-photon-dissipation bits are shown in microwave circuits only; erasing a bistable nanocavity takes ~7 ns against a 1 ns token.

## 5. Theory

Notation, formulas, derivation sketches and sources: **[docs/theory.md](docs/theory.md)**. The main relations:

- Phase diffusion: $\sigma^2=2\pi\Delta\nu\,t$, budget $\Delta\nu\le\sigma^2/(2\pi t)$ (159 Hz for 1 rad in 1 ms; 1.6 Hz for 0.1 rad).
- Photon lifetime and delay: $\tau_p=Q/(2\pi\nu_0)$, $\ell=ct/n_g$ (1 µs is about 75 m of silicon waveguide).
- Recurrent state with noise: variance gain $L/2$, memory length $L^*=2/(e\sigma)$.
- Mesh and optical-DFT error scaling: $E_0=\sqrt{2N}\sigma$, $E_c=\tfrac23N\sigma^2$ ([Hamerly model](docs/sources.md#hamerly22)).
- Zeroth-order gradient with a noisy oracle: $K\ge(d-1)+d\sigma^2/(2\mu^2\lVert g\rVert^2)$ query pairs.
- Quantum limits: Caves bound, number-phase uncertainty, Landauer limit. Attractor stability: Kramers criterion.

Two correction notes are recorded there: earlier notes quoted 6-bit linewidth budgets that cannot be reproduced (recomputed: 898 / 89.8 / 0.0898 Hz at 100 / $10^3$ / $10^6$ tokens), and an energy of 10-40 fJ for a 0.03 rad phase (the formula gives about 0.036 fJ).

## 6. Hypotheses

Twelve numbered hypotheses with falsifiers, evidence ratings (assigned for this document) and linked tests: **[docs/hypotheses.md](docs/hypotheses.md)**. Summary: H1-H3 (short computations in light), H4 (free phase cannot be long-term memory), H5-H11 (discrete long-lived state), H12 (noise-tolerant layers).

## 7. Map

![Research map](docs/map.png)

The map holds 39 ideas in three lines (short computations, memory in phase, noise as a resource), three fundamental limits and three syntheses. Colours are screening status; the figure is rendered from `data/photonic_map.json` by `scripts/render_photonic_map.py`. Per-node reason, threshold test, supporting and weakening evidence and sources: **[docs/map.md](docs/map.md)**. Ideas excluded for violating a known law: [docs/excluded.md](docs/excluded.md).

## 8. Threshold tests

Six tests find where an idea starts to work: analog phase memory with ideal technology, digital phase memory with all-optical regeneration, squeezing for GKP, a Lugiato-Lefever soliton ring, phase attractors and $Z_n$ under noise, and an optical two-photon-dissipation bit. **Tests 1 and 2 have been run (simulations); tests 3-6 are planned, not run.** Details: [docs/threshold-tests.md](docs/threshold-tests.md). Executed audit simulations (numerical checks of formulas, not of the tests) are described in [experiments/README.md](experiments/README.md).

## 9. Limitations

- Not peer reviewed; written as working notes, with the aim of becoming a preprint.
- No hardware experiment, and no end-to-end simulation of the proposed hybrids (E1-E3 are designs only).
- The diffusion law assumes white frequency noise. Real chip lasers add 1/f and thermo-refractive noise; the 31 mHz and 2.5 mHz crossing times in the hero figure are optimistic bounds, and integrated linewidths are far larger than instantaneous ones.
- Literature was gathered with an AI search tool; identifiers resolve, but claims were not all re-read. Items marked *unverified* (for example company press releases and a few relayed figures) are not confirmed.
- Evidence ratings exist for seven map nodes only; hypothesis ratings were assigned for this document.
- One node (digital WFR core) is pruned for lack of novelty rather than for a physics or math ban.
- The planning thresholds marked *assumed* (for example ~10 fJ per token for an attractor, 1 ns erase time) are our own figures.
- The November 2026 local runs in [`../legacy/`](../legacy/scale-runs-2026-11/README.md) are run records, not reproduced results; the history lists what the files do and do not support.

## 10. References

All references with identifier, record check and caveat: **[docs/sources.md](docs/sources.md)** (92 entries used). Key ones:

- Phase diffusion and linewidth: Schawlow-Townes ([encyclopedia entry](docs/sources.md#rpphot)); chip Brillouin laser, 31 mHz instantaneous linewidth ([Liu et al. 2025](docs/sources.md#liu25)); injection-locked semiconductor laser ([Sun et al. 2025](docs/sources.md#sun25)); microresonator-locked comb line ([Lv et al. 2025](docs/sources.md#lv25)); cryogenic silicon cavity ([Lewis et al. 2026](docs/sources.md#lewis26)).
- Mesh error model: [Hamerly et al. 2022](docs/sources.md#hamerly22).
- Photonic AI hardware: [Ahmed et al. 2025](docs/sources.md#ahmed25), [Pace et al. 2025](docs/sources.md#pace25).
- Discrete bits: [Marquet et al. 2024](docs/sources.md#marquet24), [Reglade et al. 2024](docs/sources.md#reglade24), [Jang et al. 2016](docs/sources.md#jang16), [Yao et al. 2023](docs/sources.md#yao23).
- Noise-aware training: [Wright et al. 2022](docs/sources.md#wright22).

## Reproduce

```bash
cd photonic
pip install -r requirements.txt
python scripts/check_photonic_numbers.py        # prints every documented number
pytest                                          # asserts numbers, recorded audit outputs, map data, docs
python scripts/build_docs.py                    # regenerates docs/map.md, excluded.md, threshold-tests.md, sources.md
python scripts/render_photonic_map.py           # docs/map.png and map.svg
python scripts/render_hero_phase_diffusion.py   # docs/assets/hero_phase_diffusion.png and .svg
python scripts/render_reasoning_hourglass.py    # docs/assets/reasoning_hourglass.png and .svg
python scripts/threshold_test1_phase_memory.py  # threshold test 1 numbers and figures
python scripts/threshold_test2_optical_regeneration.py  # threshold test 2 figures (--recompute reruns the sweeps)
```

## Layout

| Path | Content |
|---|---|
| `docs/` | methodology, map, assumptions, theory, hypotheses, threshold tests, excluded ideas, sources, history |
| `data/` | `photonic_map.json` (single data source for map and tables); `reference_records.json` (Crossref and arXiv records, checked 2026-12-04) |
| `scripts/` | number checks, figure renderers, doc builder |
| `tests/` | pytest suite |
| `experiments/` | audit simulations with recorded outputs; legacy repository audit scripts |
| `../legacy/scale-runs-2026-11/` | November 2026 local scale and ablation run records (WFR software prototype) |
