# Threshold tests

A threshold test sweeps a technology parameter (laser power, linewidth, loss, squeezing, ...) to find where an idea starts to work. If an idea fails even with ideal technology it is a real prune; if it works beyond some value, that value becomes the concrete *needed vs now* number.

> **Status of all five tests below: planned, not run.** No result in this section is a measurement or a simulation output. The simulations that *have* been executed are the audit simulations described in [../experiments/README.md](../experiments/README.md).

## Test 1: Revisit analog phase memory with ideal technology

**Status: planned, not run.**

- **Sweep:** laser linewidth (31 mHz to 200 kHz), storage loss, readout noise
- **Question:** Does continuous phase memory over N tokens work with ideal technology? Reference points: 1 rad after 1 ms needs dnu <= 159 Hz; Q = 1.2e12 for a 1 ms photon lifetime; 1 us of delay ~ 75 m of waveguide.
- **Pass/fail rule:** If yes: "pruned" becomes "waiting for technology" with thresholds. If it fails even then (shot noise in readout, error accumulation in the computation itself): stays pruned.
- **Map nodes:** Continuous phase stores itself, Limit: laser phase diffusion, Memory in phase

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
