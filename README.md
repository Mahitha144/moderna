# Quantum RNA Secondary Structure Prediction — WISER x Moderna Challenge

This is my project for the WISER Summer Program 2026, working on Moderna's
challenge: using quantum computing to predict how a short piece of RNA folds.

## Why this problem interested me

RNA is basically a string of four letters (A, U, C, G), but it doesn't stay a
flat string — it folds up because some letters pair with others, and that
shape matters a lot for how well an mRNA medicine actually works (how stable
it is, how efficiently it gets translated, etc.). There's already a really
good classical tool for this, ViennaRNA, which finds the best possible fold
using dynamic programming. What I wanted to explore is whether a quantum
algorithm could also find that same answer, and more importantly, understand
exactly where and why it starts to struggle as sequences get longer.

## What's in this repo

- `rna_fold_solver.py` — all my code: classical baselines, the quantum solver
  (QAOA), an improved training version (CVaR-QAOA), and a quantum-inspired
  baseline (simulated annealing).
- `REPORT.md` — my full write-up: the math, results, what worked, what didn't,
  and how it compares to real published research on this exact problem.
- `requirements.txt` — the two libraries you need to install.

## Setup

You don't need a GPU for any of this — it all runs fine on a normal laptop CPU.

```bash
pip install -r requirements.txt --break-system-packages
```

(If you're using a virtual environment, drop the `--break-system-packages`
flag: `python -m venv venv && source venv/bin/activate` first, then install.)

## Running it

```bash
python rna_fold_solver.py
```

This runs two test cases automatically:
1. A simple 9-letter sequence, mostly just to check everything's wired up
   correctly (should match the true answer 100%).
2. A harder 14-letter sequence I specifically went looking for — one where
   there are multiple plausible ways it could fold, so it's a genuine test
   rather than an easy win. This one takes a couple of minutes since the
   quantum part trains itself a few times to be more reliable (explained in
   REPORT.md).

## How the code is organized

I built this up in stages rather than all at once, and I kept the earlier,
simpler pieces in the file rather than deleting them, since they show the
actual progression:

- `get_reference()` — asks ViennaRNA for the true best answer
- `find_candidate_stems()` — finds every plausible RNA helix the sequence could form
- `compute_stem_energies()` — gets the real energy of each one, straight from ViennaRNA
- `exact_best_over_candidates()` — brute-force check of the best answer *within* my candidate set (my "ceiling" to compare against)
- `naive_greedy_fold()` — a deliberately simple baseline, to show where naive methods fail
- `qaoa_fold()` — the actual quantum algorithm, with a couple of reliability tricks (multiple restarts, sampling several outputs and repairing them)
- `qaoa_fold_cvar()` — a better training method for the same circuit, based on a technique real quantum-mRNA researchers use (details in REPORT.md)
- `simulated_annealing_fold()` — classical, but "quantum-inspired"
- `windowed_fold()` — an idea I tried for handling longer sequences, which honestly didn't work well — I kept it in and wrote up why, since I think that's a useful finding too
- `qaoa_noise_sweep()` — tests how the trained circuit holds up under increasing simulated hardware noise (optional advanced task)
- `partitioned_fold()` — an improved follow-up to the windowing attempt: partitions the actual conflict graph between candidate stems (not just sequence position), which measurably improved results on the 44-nt example (36% → 68% match) but still isn't a full fix — details in REPORT.md

## Where I ended up

Full results and discussion are in `REPORT.md`, but the short version: on small
sequences, the quantum approach reliably found the correct fold, including on
a genuinely hard case where a simple classical method got it wrong. I also
found a real, measurable improvement from a smarter training method (CVaR),
and an honest limitation in how far this can scale on a laptop-class simulator.

## A note on scope

I focused on structures without pseudoknots (crossing base pairs) — this is
the standard simplification most RNA folding tools make, since pseudoknots
need a fundamentally different approach and are known to be hard even for
classical methods. I only tested real quantum runs up to 14 nucleotides,
because of qubit limits on a simulator — this is explained properly in the
report, along with why I don't think a bigger computer would change that by
much.
## Project Workflow

The overall pipeline used in this project is shown below:

```
RNA Sequence
      ↓
Find Candidate Stems
      ↓
Compute Stem Energies (ViennaRNA)
      ↓
Construct QUBO Formulation
      ↓
Convert QUBO to Ising Hamiltonian
      ↓
Optimize using QAOA / CVaR-QAOA
      ↓
Classical Conflict Repair
      ↓
Final RNA Secondary Structure
```

This hybrid workflow combines classical RNA thermodynamics with quantum optimization to predict RNA secondary structures while ensuring physically valid folding solutions.
## Key Results

- Successfully reproduced the optimal RNA secondary structure for simple test sequences with **100% agreement** with the ViennaRNA reference.
- On a more challenging RNA sequence containing multiple competing folds, the proposed QAOA-based approach correctly identified the optimal structure, while a naive greedy baseline did not.
- CVaR-QAOA provided more reliable optimization than standard QAOA under limited optimization budgets.
- Simulated Annealing achieved performance comparable to the quantum approach on the evaluated benchmark sequences.
- Experiments showed that the required number of qubits increases rapidly with sequence length, making large RNA molecules difficult to simulate on current laptop-based quantum simulators.
## Limitations

- The implementation considers RNA secondary structures without pseudoknots.
- Experiments were limited to relatively short RNA sequences because of simulator memory constraints.
- Noise analysis was performed using a simplified depolarizing noise model rather than full gate-level hardware noise.
- Window-based decomposition improved scalability only partially, since long-range RNA interactions are difficult to preserve after splitting the sequence.
## Future Work

Future improvements for this project include:

- Evaluate the algorithm on real quantum hardware such as IBM Quantum systems.
- Extend the formulation to support pseudoknotted RNA structures.
- Develop improved decomposition techniques for handling longer RNA sequences.
- Investigate gate-level noise models for more realistic hardware evaluation.
- Explore more advanced quantum optimization algorithms and error mitigation techniques for larger problem sizes.

## Team Members and Contributions

### Kandukuri Mahitha (Sole Contributor)

- Conducted literature survey and background research
- Designed the QUBO formulation and Ising transformation
- Implemented classical and quantum optimization methods
- Developed and tested the QAOA and CVaR-QAOA approaches
- Performed experimental evaluation and benchmarking
- Analyzed results and identified project limitations
- Prepared the project report, presentation, and GitHub documentation