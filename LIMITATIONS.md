# Limitations and Open Questions

This document records known limitations, unproven claims, and artifacts discovered during development.

## Known Limitations

### 1. Memory Claims

**Claim:** "492 bytes/token, O(1) memory"

**Reality:** Activation memory is ~492 B/position in one forward pass over `torch.arange(N)` with no text. Total memory is O(N). The model carries no recurrent state between tokens, and recall has never been tested.

**Status:** Supported with caveat.

### 2. Phase-Locking Stability Boost

**Claim:** "Phase-locking boosts stability ×42"

**Reality:** This is a float32 rounding artifact. In exact arithmetic, `2*pi*2^m*i` is an exact multiple of 2π, so RC stays ~0.98 at every length. The locking step subtracts each group's mean phase, so pure noise gives RC ~0.45. The reported 0.464 at 100M is noise level.

**Status:** Artifact.

### 3. Transformer Parity

**Claim:** "Competitive with matched transformer baseline"

**Reality:** Both models reach CE ~3.1 on WikiText-2 char, which is near a unigram baseline. The transformer has d_model=8 and ~12.6k params, the run used a single seed, and the best epoch was selected on the validation set. Results are seed-sensitive.

**Status:** Inconclusive.

### 4. Event-Driven / Spiking

**Claim:** "Event-driven system" / "spiking network"

**Reality:** Spikes are computed densely at every position and enter the readout only as scalar features. The 32 parallel resonators are kept active by construction via homeostatic regulation, not selectively activated.

**Status:** Misleading terminology; clarified as "densely computed spikes used as features."

### 5. Matrix Multiplication

**Claim:** "Replaces matmul"

**Reality:** The code uses `nn.Linear` (matrix multiplication) in embeddings and the readout head. Only the resonance core avoids dense matmuls.

**Status:** Overstated; core avoids matmul, but embeddings and readout use it.

## Missing Components

### 1. Hardware and Optics

No optical hardware implementation, photonics simulation, or noise model exists. Claims about "excellent for photonics" or "energy efficiency" are theoretical and unvalidated.

### 2. Recall Testing

The model has never been tested for associative recall (e.g., MQAR) or long-range dependencies. Only next-token prediction has been measured.

### 3. Statistical Rigor

Most experiments use single seeds. Confidence intervals and statistical significance testing are absent.

### 4. Scale and Baselines

- No BPE / subword tokenization
- No comparison to sliding-window transformers or modern attention variants
- No training budgets beyond toy experiments (~80 epochs on WikiText-2 char)
- No evaluation on standard benchmarks (GLUE, SuperGLUE, etc.)

## Hypotheses Requiring Validation

### H1: Resonant Field Plasticity (RFP) for LM Dominance

RFP v0 is implemented but its necessity for LM quality remains unproven. CE parity experiments (Exp 09) suggest narrow readout is the main gap, not RFP.

### H2: Sub-linear Time Complexity

Time complexity is still ~O(n) in practice on GPU. Sparse or event-driven execution has not been demonstrated.

### H3: Scaling Beyond Toy Tasks

All results are on character-level WikiText-2 or synthetic tasks. Real-world performance at scale is unknown.

## Recent Corrections (December 2026)

- Removed the README sentence that every commit is GPG-signed. On `origin/main` at the time of this change (51 commits), `git log --format=%G?` reports 21 commits with no signature (`N`) and 30 with a signature this environment cannot check (`E`), because `gpg.ssh.allowedSignersFile` is not configured.
- Corrected "infinite context" to "long context with O(N) total memory"
- Removed "very high energy efficiency" (no power measurements)
- Clarified "spiking/event-driven" to "densely computed spikes as features"
- Noted WikiText-2 is CC BY-SA licensed

## See Also

- [`docs/13-project-status-snapshot.md`](docs/13-project-status-snapshot.md) — current state
- [`docs/14-core-readiness-and-breakthrough-matrix.md`](docs/14-core-readiness-and-breakthrough-matrix.md) — hypothesis matrix
- [`docs/16-next-phases-verified.md`](docs/16-next-phases-verified.md) — open work
