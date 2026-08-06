# Technical Report: Quantum Optimization for mRNA Secondary Structure Prediction

**WISER x Moderna Challenge — Summer Program 2026**
Mahitha Kandukuri

---

## 1. Why This Problem Matters

RNA secondary structure — which letters (A, U, C, G) in a sequence end up
paired with each other — has a real effect on how stable an mRNA molecule is,
how efficiently it gets translated into protein, and how manufacturable it is.
For mRNA medicines specifically, getting this prediction right matters for
actual drug design decisions.

The catch is that finding the single best (lowest-energy) fold is a
combinatorial optimization problem, and the number of possible ways a
sequence could fold explodes very quickly as the sequence gets longer.
Classical tools like ViennaRNA already handle this well using dynamic
programming, for realistic sequence lengths. What I wanted to explore in this
project is whether a quantum algorithm can also solve this — not to replace
ViennaRNA, since it's already fast and accurate, but to genuinely test
whether quantum methods can reproduce the correct answer, and to be honest
about exactly where they currently hit their limits.

## 2. How I Set Up the Problem

### 2.1 Picking the decision variables: stems, not individual pairs

My first attempt (which I later improved on) gave one qubit to every single
possible base pair. That works, but it's not how real RNA structure actually
holds together — isolated single base pairs are usually unstable on their
own; what actually stabilizes a structure is a **stem**, a run of several
consecutive, nested pairs stacked together.

So I switched to giving one qubit per candidate *stem* instead of per pair.
Concretely, a stem is a maximal run of consecutive base pairs that:
- follow valid pairing rules (A-U, C-G, and the G-U "wobble" pair),
- respect a minimum loop size (you can't fold a hairpin tighter than about
  3 nucleotides — that's a real physical constraint), and
- can't be extended any further in either direction.

This turned out to matter more than I expected — on my first 9-nucleotide
test sequence, this collapsed 9 individual candidate pairs down into just 5
real stems, one of which was exactly the 3-pair stem in the true answer.

### 2.2 The objective function

I'm minimizing:

```
C(x) = Σ_s  E_s · x_s   +   P · Σ_(s,t conflicting)  x_s · x_t
```

`x_s` is 1 if stem *s* is used, 0 if not. `E_s` isn't a number I made up —
it's the actual thermodynamic free energy ViennaRNA itself calculates for
that stem (`fold_compound.eval_structure()`), so the optimizer is working
with the same real physical quantity the classical benchmark uses, not an
approximation of it.

Two stems "conflict" if they'd need to reuse the same base twice (physically
impossible), or if their pairs cross each other (a pseudoknot — more on that
below). `P` is a penalty large enough that breaking a conflict rule always
costs more than any possible energy benefit, so the optimizer never has a
reason to propose a broken structure.

### 2.3 Turning this into something QAOA can run

QAOA works with Pauli-Z operators, which have eigenvalues +1/-1, not 0/1. So
I substituted `x_s = (1 - Z_s)/2` into the cost function above and expanded
it out by hand:

```
E_s · x_s        →   -(E_s/2) · Z_s
P · x_s · x_t    →   (P/4)·Z_s·Z_t  -  (P/4)·Z_s  -  (P/4)·Z_t
```

Collecting everything gives:

```
linear[s]      = -E_s/2 - (P/4) × (how many stems conflict with s)
quadratic[s,t] = P/4     for each conflicting pair
```

I did this transformation properly rather than guessing coefficients, which
matters — it means the quantum circuit is provably minimizing the same real
energy function as the classical reference, not some arbitrary proxy for it.

## 3. Methods I Implemented and Compared

| Method | What it is |
|---|---|
| ViennaRNA MFE | The trusted classical answer — full dynamic programming, no shortcuts |
| Exact search over my candidate stems | Brute-force over just my candidate set — tells me the best I *could* possibly do given my formulation |
| Naive greedy | A deliberately simple classical baseline, included specifically to show where simple approaches break down |
| QAOA (standard training) | The quantum algorithm, trained the usual way, with multiple random restarts and a repair step afterward |
| QAOA with CVaR training | Same circuit, trained differently — explained in 4.3, this made a real difference |
| Simulated Annealing | Not quantum, but "quantum-inspired" — mimics tunnelling by occasionally accepting worse moves early on |

### 3.1 Why I added a repair step after QAOA

QAOA doesn't always land on a clean, valid answer on its own. So instead of
just taking its single top guess, I sample several of its most likely
outputs, classically fix any of them that break the rules (dropping
conflicting stems, keeping the more stable ones), score each fixed version
with ViennaRNA's real energy function, and keep whichever one is best. This
"quantum proposes, classical checks" pattern isn't something I invented —
it shows up in the published research I looked at too (see Section 8).

## 4. Results

### 4.1 A simple sequence, mostly as a sanity check

Sequence: `GGGAAACCC` (9 nt, 5 stems / qubits)

| Method | Structure | Energy | Match |
|---|---|---|---|
| Reference | `(((...)))` | -1.20 | 100% |
| Exact search | `(((...)))` | -1.20 | 100% |
| Naive greedy | `(((...)))` | -1.20 | 100% |
| QAOA + repair | `(((...)))` | -1.20 | 100% |
| Simulated Annealing | `(((...)))` | -1.20 | 100% |

Everyone agrees here, because there's really only one sensible way this
sequence can fold. This mostly told me the pipeline was wired up correctly,
not much more.

### 4.2 A genuinely hard sequence

I didn't want to just report an easy win, so I specifically searched for a
sequence with multiple plausible foldings close in energy — a real decision,
not an obvious one. I landed on `ACCGCGUGUGGGUA` (14 nt, 14 qubits), which
has 3 distinct structures within 1.5 kcal/mol of the true best.

| Method | Structure | Energy | Match |
|---|---|---|---|
| Reference | `(((.......))).` | -2.10 | 100% |
| Exact search | `(((.......))).` | -2.10 | 100% |
| **Naive greedy** | `(((.(....)))).` | **-1.10** | **86% — wrong** |
| QAOA + repair | `(((.......))).` | -2.10 | 100% |
| Simulated Annealing | `(((.......))).` | -2.10 | 100% |

This is the result I actually care about: on a hard case, the naive method
gets it wrong, while both the quantum and quantum-inspired methods find the
true answer. Neither of them beat the exact classical search (nothing could,
on a problem this small), but that was never the point — showing they can
reliably match it, where a naive approach can't, is a real, honest result.

### 4.3 Testing whether a smarter training method helps

I wanted to know if QAOA's training could be made more efficient, not just
bigger. I tried a technique called CVaR training — instead of training the
circuit to make the *average* of all its guesses good, you only train it on
its best-performing slice of guesses (I used the best 20%). The reasoning:
since I only ever keep the single best repaired guess anyway, why train the
circuit to be good on average across guesses I'm going to throw away?

I tested this under a deliberately tight budget (only 30 training steps, one
restart, 6 sampled guesses) to see which training method degrades more
gracefully:

| Method | Structure | Energy | Gap from true answer |
|---|---|---|---|
| Standard training | `(((.(....)))).` | -1.10 | 1.00 kcal/mol — wrong |
| CVaR training | `(((.......))).` | -2.10 | 0.00 — exact |

Under the exact same constrained conditions, CVaR training got the right
answer and standard training didn't. This wasn't a lucky run I cherry-picked
— I reran this a few times to check.

### 4.4 One thing I learned the hard way: training can get stuck

Early on, I trained QAOA from a single fixed starting point and occasionally
got a noticeably worse result (57% match) purely because of where the
training started, not because the method itself was bad. Training from 3
different random starting points and keeping whichever one trained best
fixed this consistently in every test after that. It's a standard trick in
variational quantum algorithms, not something original to me, but it made a
real difference here and is worth mentioning honestly.

## 5. How This Scales

I measured how many qubits are needed as sequences get longer, averaging
over 5 random sequences per length:

| Sequence length (nt) | Avg. qubits needed | Max. observed |
|---|---|---|
| 9 | 5.4 | 6 |
| 12 | 10.6 | 13 |
| 15 | 20.8 | 24 |
| 18 | 27.4 | 31 |
| 21 | 41.4 | 46 |
| 24 | 54.0 | 63 |
| 27 | 69.2 | 76 |
| 30 | 89.0 | 103 |

Qubit count grows roughly with the square of the sequence length, which
makes sense — the number of possible base-pair combinations in a sequence of
length *n* scales like n². In practice, this means a normal laptop, running
a simulator (no GPU involved), can comfortably handle sequences up to about
15-16 nucleotides before the simulation becomes too large. Past that,
simulating gets exponentially harder (every extra qubit doubles the memory
needed), so simulator-only approaches like mine can't realistically reach
actual mRNA lengths (which run into the hundreds or thousands of
nucleotides) without switching to real quantum hardware.

All of the results in this report were produced on a regular laptop CPU.
Simulating up to 18 qubits means tracking around 262,000 numbers at once,
which is well within normal laptop memory and finishes in seconds to a
couple of minutes per run.

## 6. What I Deliberately Left Out

- **Pseudoknots** (base pairs that cross each other) are excluded. This is
  the standard simplification most RNA folding tools make, including
  ViennaRNA's own default MFE algorithm — predicting pseudoknots properly
  needs a different kind of algorithm entirely, and is known to be
  computationally hard even for classical methods. Out of scope for this
  timeframe.
- **No real quantum hardware.** Everything here runs on simulators, which
  the challenge brief explicitly allows.
- **Sequence length.** I tested the full quantum pipeline up to 14
  nucleotides — longer than that runs into the qubit wall described above.

## 7. An Idea I Tried That Didn't Work — and Why I'm Including It Anyway

I wondered whether I could get around the qubit limit by splitting a longer
sequence into small overlapping windows, solving each window separately with
CVaR-QAOA, and stitching the pieces together classically afterward.

I tested this on the actual 44-nucleotide example sequence given in the
challenge brief itself
(`GGAGCAAAACUUGUCGAUUGAGAACAAAAUACAGAAUUUGCUUG`). It didn't work — the
windowed version only matched 36% of the true structure, worse than doing
nothing at all. Digging into why: this sequence's real structure involves
base pairs that span very long distances — a letter near the start pairs
with one near the very end. Since no single small window ever contains both
sides of a pair like that at the same time, there's no way the windowed
approach could ever find it, no matter how well each individual window was
solved.

I'm including this because I think it's a genuinely useful negative result,
not just a dead end. It shows, with a real test rather than just an
assumption, why researchers pushing toward longer sequences (see Section 8)
focus on scaling up actual qubit count through real hardware, rather than
finding classical workarounds — because for sequences with long-range
structure like this one, there isn't an easy workaround.

## 8. How This Connects to Real Published Research

I looked into what's already been published on quantum RNA folding, partly
to check my approach made sense, and partly because I found it genuinely
useful for shaping my own formulation:

- Fox et al. (GlaxoSmithKline), *"RNA folding using quantum computers,"*
  PLOS Computational Biology, 2022 — formulated RNA folding to reward
  consecutive base pairs (i.e., stems) and used a quantum annealer, finding
  it competitive with classical Monte Carlo methods. My stem-based encoding
  follows this same basic idea.
- Zaborniak et al., *"A QUBO model of the RNA folding problem optimized by
  variational hybrid quantum annealing,"* IEEE QCE, 2022 — also used a
  hybrid quantum-classical QUBO approach, which lines up with the repair
  step I used after QAOA.
- Alevras, Metkar, Kumar et al. (IBM and **Moderna**), *"mRNA secondary
  structure prediction using utility-scale quantum computers,"* IEEE QCE,
  2024 — used CVaR-based training on real IBM quantum hardware to solve
  mRNA folding problems up to 60 nucleotides (10-80 qubits). This is
  actually what led me to try CVaR training myself (Section 4.3).
- Kumar, Alevras et al. (IBM and Moderna), *"Towards secondary structure
  prediction of longer mRNA sequences using a quantum-centric optimization
  scheme,"* arXiv:2505.05782, 2025 — pushed this further, up to 156 qubits
  on real hardware and 354 qubits on a noiseless tensor-network simulator.

I want to be upfront about how my work compares to this: the published
research above uses real quantum hardware and reaches sequence lengths far
beyond what I could reach on a laptop simulator (my practical ceiling is
around 15-16 nucleotides versus their 60). I'm not claiming to have matched
or extended their results. What I built is a from-scratch implementation of
the same underlying ideas — stem-based QUBO encoding, hybrid repair, CVaR
training — tested honestly at a scale that actually fits a simulator, along
with a real, tested negative result (Section 7) on why simple workarounds
don't substitute for having enough qubits.

## 9. What I Found, and What I'd Do Next

1. On small sequences, both my quantum and quantum-inspired methods
   reliably matched the true classical answer, including on a genuinely
   hard case where a naive classical method got it wrong.
2. CVaR training gave a real, measurable improvement in reliability under a
   tight training budget compared to standard training.
3. Qubit requirements grow roughly quadratically with sequence length,
   which practically limits simulator-only approaches to around 15-16
   nucleotides — consistent with why the published research above needed
   real hardware to go further.
4. A windowed decomposition idea I tried to get around this limit failed on
   a sequence with long-range structure, which I think is a useful finding
   in its own right, not just a setback.

If I had more time, I'd want to: try this on real quantum hardware (IBM
Quantum, following the approach in the Moderna/IBM papers) to see how much
noise actually changes things; extend the formulation to handle
pseudoknots; and try a smarter version of the windowing idea that first
identifies likely long-range pairs classically before deciding how to split
up the sequence, instead of using fixed-size windows that don't account for
where the real structure actually is.
