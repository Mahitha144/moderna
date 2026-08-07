# Quantum RNA Secondary Structure Prediction — WISER x Moderna Challenge

This is my project for the WISER Summer Program 2026, working on Moderna's
challenge: using quantum computing to predict how a short piece of RNA folds.

## The Challenge

Moderna's challenge asks: can a quantum or quantum-inspired algorithm predict
RNA secondary structure (which letters in a sequence pair with each other) for
short sequences, matching the known correct answer from classical tools like
ViennaRNA — and how do the required quantum resources (qubits, circuit depth)
scale as sequences get longer? The goal isn't to outperform classical methods,
but to demonstrate feasibility on small cases and honestly analyze scaling
limits.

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

## Limitations and Next Steps

**Limitations:**
- I focused on structures without pseudoknots (crossing base pairs) — the
  standard simplification most RNA folding tools make, since pseudoknots need
  a fundamentally different approach and are hard even classically.
- Real quantum runs only go up to 14-16 nucleotides, because of qubit limits
  on a simulator (memory doubles per extra qubit) — explained fully in
  `REPORT.md`, along with why a bigger computer wouldn't change this by much.
- No real quantum hardware was used — simulators only, which the challenge
  brief explicitly allows.
- The noise-robustness test used a simplified end-of-circuit noise model, not
  full gate-by-gate hardware noise.
- Two decomposition strategies for longer sequences (windowing, then
  graph-based partitioning) gave partial improvement (36% → 68% match on a
  44-nt test) but not a complete fix — the underlying qubit-scaling limit is
  still the real bottleneck.

**If I had more time, I'd prioritize:**
1. Testing on real quantum hardware (IBM Quantum), following the approach in
   the Moderna/IBM research cited in `REPORT.md`.
2. Extending the formulation to handle pseudoknots.
3. Refining the graph-partitioning decomposition with weighted edges (protect
   high-stability conflicts specifically) to push past the 68% result.
4. Testing gate-level (not just end-of-circuit) noise models at larger qubit
   counts.

## Team and Contributions

This was an individual submission.

- **Mahitha Kandukuri** — problem formulation, all code (baselines, QAOA,
  CVaR-QAOA, simulated annealing, noise testing, decomposition experiments),
  testing and validation, report, and presentation.

I used AI assistance (Claude) as a coding and research tool throughout this
project — for writing and debugging code, researching related published work,
and drafting documentation — under my direction and review. All formulation
choices, test design, and interpretation of results were mine.

## Author

Mahitha Kandukuri
