"""
Moderna x WISER - mRNA Secondary Structure Prediction via Quantum Optimization
DEEP VERSION v2: stem-based encoding + real thermodynamic energies + hybrid repair
====================================================================================
WHAT CHANGED FROM v1 (and why it matters):

  v1 problem: 1 qubit per individual base pair, with a made-up reward (+1) and
  made-up penalty (5). This ignored real RNA physics (stacking pairs are much
  more stable together than alone) and had no principled math connecting the
  QUBO to an actual energy.

  v2 fixes this in three ways:
    1. STEMS, not individual pairs. A "stem" is a run of consecutive nested
       base pairs (a real helix). 1 qubit per CANDIDATE STEM instead of per
       pair. This is both fewer qubits AND physically meaningful -- single
       isolated base pairs are usually unstable in real RNA; multi-pair
       stems are what actually hold structures together.
    2. REAL ENERGIES. Each candidate stem's cost coefficient comes directly
       from ViennaRNA's own thermodynamic model (nearest-neighbor / Turner
       rules) -- not a guess. This means the quantum optimizer is truly
       trying to minimize real folding free energy, same objective as the
       classical benchmark.
    3. PROPER QUBO -> ISING MATH. The classic mapping x = (1 - Z) / 2 is used
       to correctly convert "minimize sum(E_s * x_s) + penalty for conflicts"
       into the Pauli-Z Hamiltonian QAOA needs. This replaces v1's guessed
       reward/penalty numbers with an exact, derivable transformation.
    4. HYBRID REPAIR. QAOA (like all near-term quantum optimizers) doesn't
       always land exactly on a clean, non-conflicting answer. So we sample
       several of its most likely outputs, classically repair each one
       (remove any conflicting stems, keeping the more stable ones), score
       every repaired candidate with ViennaRNA's real energy function, and
       keep the best. This "quantum proposes, classical verifies" pattern
       is exactly the hybrid approach real RNA-folding-on-quantum research
       uses (e.g. Fox et al., stem-based quantum annealing for RNA folding).

  We ALSO add an exact brute-force search over the same candidate stems.
  This isn't quantum, but it tells us the best possible answer achievable
  within our candidate-stem space -- our "ceiling" to compare QAOA against,
  the same role Baseline C (exact LP) played in the Nestle project.
"""

import itertools
import numpy as np
import pandas as pd
import RNA


WC_PAIRS = {("A", "U"), ("U", "A"), ("C", "G"), ("G", "C"), ("G", "U"), ("U", "G")}


# ---------------------------------------------------------------------------
# 1. Reference (ground truth) from ViennaRNA's full dynamic-programming solve
# ---------------------------------------------------------------------------

def get_reference(sequence):
    structure, mfe = RNA.fold(sequence)
    return structure, mfe


# ---------------------------------------------------------------------------
# 2. Candidate stems (grouped consecutive base pairs = real helices)
# ---------------------------------------------------------------------------

def find_candidate_stems(sequence, min_loop=3):
    n = len(sequence)
    all_pairs = set()
    for i in range(n):
        for j in range(i + min_loop + 1, n):
            if (sequence[i], sequence[j]) in WC_PAIRS:
                all_pairs.add((i, j))

    stems = []
    for (i, j) in sorted(all_pairs):
        if (i - 1, j + 1) in all_pairs:
            continue  # this pair is just an extension of a longer stem; skip
        length = 1
        while (i + length, j - length) in all_pairs:
            length += 1
        stems.append({"i": i, "j": j, "length": length})
    return stems


def stem_pairs(stem):
    return [(stem["i"] + k, stem["j"] - k) for k in range(stem["length"])]


def stem_positions(stem):
    pairs = stem_pairs(stem)
    return set(a for a, b in pairs) | set(b for a, b in pairs)


def stems_conflict(s1, s2):
    """True if two stems can't both be used: they share a base, or they cross (pseudoknot)."""
    if stem_positions(s1) & stem_positions(s2):
        return True
    for (a, b) in stem_pairs(s1):
        for (c, d) in stem_pairs(s2):
            if (a < c < b < d) or (c < a < d < b):
                return True
    return False


def build_structure(sequence, stems, chosen_indices):
    dot = ["."] * len(sequence)
    for idx in chosen_indices:
        for (a, b) in stem_pairs(stems[idx]):
            dot[a] = "("
            dot[b] = ")"
    return "".join(dot)


# ---------------------------------------------------------------------------
# 3. Real thermodynamic energy per candidate stem (from ViennaRNA itself)
# ---------------------------------------------------------------------------

def compute_stem_energies(sequence, stems):
    fc = RNA.fold_compound(sequence)
    energies = []
    for stem in stems:
        structure = build_structure(sequence, stems, [stems.index(stem)])
        e = fc.eval_structure(structure)
        energies.append(e)
    return energies


# ---------------------------------------------------------------------------
# 4. Exact brute-force over the SAME candidate stems (our "ceiling" baseline)
# ---------------------------------------------------------------------------

def exact_best_over_candidates(sequence, stems):
    fc = RNA.fold_compound(sequence)
    n = len(stems)
    best = {"energy": float("inf"), "indices": [], "structure": "." * len(sequence)}

    def backtrack(idx, chosen):
        nonlocal best
        if idx == n:
            structure = build_structure(sequence, stems, chosen)
            energy = fc.eval_structure(structure)
            if energy < best["energy"]:
                best = {"energy": energy, "indices": list(chosen), "structure": structure}
            return
        backtrack(idx + 1, chosen)  # skip this stem
        if all(not stems_conflict(stems[idx], stems[k]) for k in chosen):
            chosen.append(idx)
            backtrack(idx + 1, chosen)
            chosen.pop()

    backtrack(0, [])
    return best


# ---------------------------------------------------------------------------
# 5. QAOA with a PROPER QUBO -> Ising transformation using real energies
# ---------------------------------------------------------------------------

def build_ising_coefficients(stem_energies, stems, penalty_scale=3.0):
    """
    We want to MINIMIZE:  C(x) = sum_s E_s * x_s  +  P * sum_{conflicting s,t} x_s * x_t
    where x_s in {0,1} means "stem s is used".

    Standard QUBO -> Ising substitution: x_s = (1 - Z_s) / 2   (Z_s in {+1,-1})

    Substituting and expanding (dropping the constant term, which doesn't
    affect *which* answer is optimal):
        E_s * x_s          -> -(E_s/2) * Z_s
        P * x_s * x_t       -> (P/4) * Z_s*Z_t - (P/4)*Z_s - (P/4)*Z_t

    So:
      linear coefficient on Z_s   = -E_s/2 - (P/4) * (number of stems conflicting with s)
      quadratic coefficient Z_s*Z_t = P/4   for every conflicting pair (s, t)

    P (penalty_scale * max|E|) is picked large enough that violating a
    conflict is always worse than any possible energy gain -- this guarantees
    QAOA is discouraged from ever proposing an invalid (overlapping/crossing)
    pair of stems.
    """
    n = len(stems)
    max_abs_e = max(abs(e) for e in stem_energies) if stem_energies else 1.0
    P = penalty_scale * max_abs_e

    conflict_pairs = [
        (s, t) for s, t in itertools.combinations(range(n), 2)
        if stems_conflict(stems[s], stems[t])
    ]

    linear = [-(stem_energies[s] / 2) for s in range(n)]
    for (s, t) in conflict_pairs:
        linear[s] -= P / 4
        linear[t] -= P / 4
    quadratic = {(s, t): P / 4 for (s, t) in conflict_pairs}

    return linear, quadratic, P


def qaoa_fold(sequence, stems, stem_energies, n_layers=3, steps=150, n_samples=24, n_restarts=3, verbose=True):
    import pennylane as qml
    from pennylane import numpy as pnp

    n_qubits = len(stems)
    if n_qubits > 18:
        raise ValueError(f"{n_qubits} stems is too many for a quick simulator run (keep <=18).")

    linear, quadratic, P = build_ising_coefficients(stem_energies, stems)
    if verbose:
        print(f"  Penalty strength P = {P:.2f} (real energies range up to {max(abs(e) for e in stem_energies):.2f} kcal/mol)")

    coeffs, obs = [], []
    for s in range(n_qubits):
        coeffs.append(linear[s])
        obs.append(qml.PauliZ(s))
    for (s, t), c in quadratic.items():
        coeffs.append(c)
        obs.append(qml.PauliZ(s) @ qml.PauliZ(t))

    cost_h = qml.Hamiltonian(coeffs, obs)
    mixer_h = qml.qaoa.x_mixer(range(n_qubits))

    def layer(gamma, alpha):
        qml.qaoa.cost_layer(gamma, cost_h)
        qml.qaoa.mixer_layer(alpha, mixer_h)

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(params):
        for w in range(n_qubits):
            qml.Hadamard(wires=w)
        qml.layer(layer, n_layers, params[0], params[1])
        return qml.expval(cost_h)

    # --- MULTI-RESTART TRAINING ---
    # QAOA's angle-training can get stuck depending on where it starts (like
    # a ball rolling downhill can land in different valleys). We train from
    # several different random starting points and keep whichever ends with
    # the lowest cost -- a standard, legitimate technique for making
    # variational quantum algorithms more reliable, not just faster.
    rng_restart = np.random.default_rng(0)
    best_params, best_final_cost = None, np.inf
    for restart in range(n_restarts):
        if restart == 0:
            params = pnp.array([[0.5] * n_layers, [0.5] * n_layers], requires_grad=True)
        else:
            params = pnp.array(rng_restart.uniform(0, np.pi, (2, n_layers)), requires_grad=True)
        opt = qml.AdagradOptimizer(stepsize=0.3)
        for step in range(steps):
            params, cost_val = opt.step_and_cost(circuit, params)
        if verbose:
            print(f"  [QAOA restart {restart}] final cost={cost_val:.2f}")
        if cost_val < best_final_cost:
            best_final_cost, best_params = cost_val, params
    params = best_params

    @qml.qnode(dev)
    def probs_circuit(params):
        for w in range(n_qubits):
            qml.Hadamard(wires=w)
        qml.layer(layer, n_layers, params[0], params[1])
        return qml.probs(wires=range(n_qubits))

    probs = np.array(probs_circuit(params))

    # --- HYBRID REPAIR STEP ---
    # Take the top-N most likely bitstrings QAOA found, repair each so it's a
    # valid (conflict-free) structure, score each with REAL ViennaRNA energy,
    # keep the best. This is the "quantum proposes, classical verifies" step.
    fc = RNA.fold_compound(sequence)
    top_indices = np.argsort(probs)[::-1][:n_samples]

    candidates = []
    for idx in top_indices:
        bits = format(int(idx), f"0{n_qubits}b")
        active = [s for s in range(n_qubits) if bits[s] == "1"]
        # greedy repair: sort by energy (most stable/negative first), keep if no conflict
        active_sorted = sorted(active, key=lambda s: stem_energies[s])
        kept = []
        for s in active_sorted:
            if all(not stems_conflict(stems[s], stems[k]) for k in kept):
                kept.append(s)
        structure = build_structure(sequence, stems, kept)
        energy = fc.eval_structure(structure)
        candidates.append({
            "bitstring": bits,
            "probability": float(probs[idx]),
            "kept_stems": kept,
            "structure": structure,
            "energy": energy,
        })

    best = min(candidates, key=lambda c: c["energy"])
    return best, candidates, best_final_cost


# ---------------------------------------------------------------------------
# 5b. Naive classical baseline: single-pass greedy (no backtracking)
#     Included specifically to show where SIMPLE heuristics fail -- this is
#     what makes the comparison meaningful rather than one-sided.
# ---------------------------------------------------------------------------

def naive_greedy_fold(sequence, stems, stem_energies):
    order = sorted(range(len(stems)), key=lambda i: stem_energies[i])
    kept = []
    for i in order:
        if all(not stems_conflict(stems[i], stems[k]) for k in kept):
            kept.append(i)
    structure = build_structure(sequence, stems, kept)
    fc = RNA.fold_compound(sequence)
    return {"kept_stems": kept, "structure": structure, "energy": fc.eval_structure(structure)}


# ---------------------------------------------------------------------------
# 6. Quantum-inspired baseline: simulated annealing over the same stems
# ---------------------------------------------------------------------------

def simulated_annealing_fold(sequence, stems, stem_energies, iterations=3000, seed=0):
    fc = RNA.fold_compound(sequence)
    n = len(stems)
    rng = np.random.default_rng(seed)

    def random_valid_subset():
        order = rng.permutation(n)
        kept = []
        for s in order:
            if rng.random() < 0.5 and all(not stems_conflict(stems[s], stems[k]) for k in kept):
                kept.append(int(s))
        return kept

    def energy_of(kept):
        return fc.eval_structure(build_structure(sequence, stems, kept))

    current = random_valid_subset()
    current_e = energy_of(current)
    best, best_e = current[:], current_e

    T0, T_end = 5.0, 0.05
    for step in range(iterations):
        T = T0 * (T_end / T0) ** (step / iterations)
        candidate = current[:]
        s = int(rng.integers(0, n))
        if s in candidate:
            candidate.remove(s)
        elif all(not stems_conflict(stems[s], stems[k]) for k in candidate):
            candidate.append(s)
        else:
            continue
        cand_e = energy_of(candidate)
        delta = cand_e - current_e
        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-6)):
            current, current_e = candidate, cand_e
            if current_e < best_e:
                best, best_e = current[:], current_e

    return {"kept_stems": best, "structure": build_structure(sequence, stems, best), "energy": best_e}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def run_pipeline(sequence, min_loop=3, n_layers=3, steps=150, verbose=True):
    print(f"\n{'='*70}\nSequence: {sequence}  (length {len(sequence)})\n{'='*70}")

    ref_structure, ref_mfe = get_reference(sequence)
    print(f"\n[Reference - ViennaRNA full MFE search]")
    print(f"  Structure: {ref_structure}")
    print(f"  Energy:    {ref_mfe:.2f} kcal/mol")

    stems = find_candidate_stems(sequence, min_loop=min_loop)
    stem_energies = compute_stem_energies(sequence, stems)
    print(f"\n[Candidate stems: {len(stems)} -> {len(stems)} qubits]")
    for s, e in zip(stems, stem_energies):
        pairs_str = ",".join(f"{a}-{b}" for a, b in stem_pairs(s))
        print(f"  stem {pairs_str}: energy={e:.2f} kcal/mol")

    exact = exact_best_over_candidates(sequence, stems)
    print(f"\n[Exact search over candidate stems - our 'ceiling']")
    print(f"  Structure: {exact['structure']}")
    print(f"  Energy:    {exact['energy']:.2f} kcal/mol")

    greedy = naive_greedy_fold(sequence, stems, stem_energies)
    print(f"\n[Naive greedy - simple classical baseline, no backtracking]")
    print(f"  Structure: {greedy['structure']}")
    print(f"  Energy:    {greedy['energy']:.2f} kcal/mol")

    print(f"\n[QAOA - quantum, simulated, {len(stems)} qubits]")
    qaoa_best, qaoa_candidates, cost_history = qaoa_fold(
        sequence, stems, stem_energies, n_layers=n_layers, steps=steps, verbose=verbose
    )
    print(f"  Structure: {qaoa_best['structure']}")
    print(f"  Energy:    {qaoa_best['energy']:.2f} kcal/mol")
    print(f"  (chosen from top {len(qaoa_candidates)} sampled bitstrings, then classically repaired)")

    print(f"\n[Simulated Annealing - quantum-inspired, classical]")
    sa_best = simulated_annealing_fold(sequence, stems, stem_energies)
    print(f"  Structure: {sa_best['structure']}")
    print(f"  Energy:    {sa_best['energy']:.2f} kcal/mol")

    def match_pct(s):
        return 100 * sum(a == b for a, b in zip(s, ref_structure)) / len(ref_structure)

    summary = pd.DataFrame([
        {"method": "Reference (ViennaRNA full MFE)", "structure": ref_structure, "energy": ref_mfe, "match_%": 100.0},
        {"method": "Exact search (candidate stems)", "structure": exact["structure"], "energy": exact["energy"], "match_%": match_pct(exact["structure"])},
        {"method": "Naive greedy (simple classical)", "structure": greedy["structure"], "energy": greedy["energy"], "match_%": match_pct(greedy["structure"])},
        {"method": "QAOA + classical repair (hybrid)", "structure": qaoa_best["structure"], "energy": qaoa_best["energy"], "match_%": match_pct(qaoa_best["structure"])},
        {"method": "Simulated Annealing (quantum-inspired)", "structure": sa_best["structure"], "energy": sa_best["energy"], "match_%": match_pct(sa_best["structure"])},
    ])
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(summary.to_string(index=False))
    return summary, stems, stem_energies, qaoa_candidates, cost_history


if __name__ == "__main__":
    # Test 1: simple hairpin -- sanity check, should be a clean 100% match
    run_pipeline("GGGAAACCC", n_layers=3, steps=150)

    # Test 2: HARD case -- multiple competing near-optimal foldings (14 qubits).
    # This is the key demo: naive greedy actually gets this one WRONG, while
    # QAOA+hybrid-repair and simulated annealing both find the true optimum.
    run_pipeline("ACCGCGUGUGGGUA", n_layers=4, steps=200)


# ---------------------------------------------------------------------------
# 7. CVaR-QAOA -- a smarter training objective (real technique from the
#    literature, e.g. Barkoutsos et al. 2020, and used in the 2025
#    "utility-scale" quantum mRNA folding paper we researched).
#
#    WHY THIS HELPS (plain English):
#    Normal QAOA training tries to make the AVERAGE of all its guesses good.
#    That's wasteful -- if it's making 1000 guesses and only the best 100
#    matter (we only keep the best guess anyway, via hybrid repair), why
#    train it to make the AVERAGE guess good? CVaR training only scores the
#    best alpha% of guesses (e.g. best 20%), so the circuit is pushed
#    specifically toward "make my BEST guesses even better", which lines up
#    exactly with how we actually use the output (top-N sampling + repair).
# ---------------------------------------------------------------------------

def qaoa_fold_cvar(sequence, stems, stem_energies, n_layers=3, steps=150,
                    n_samples=24, n_restarts=3, alpha=0.2, verbose=True):
    import pennylane as qml
    from pennylane import numpy as pnp

    n_qubits = len(stems)
    if n_qubits > 18:
        raise ValueError(f"{n_qubits} stems is too many for a quick simulator run (keep <=18).")

    linear, quadratic, P = build_ising_coefficients(stem_energies, stems)

    # Precompute the QUBO cost for EVERY possible bitstring, classically,
    # once. This is only feasible because n_qubits is small (<=18 -> at most
    # 262144 bitstrings) -- exactly the same simulator-size limit as before.
    n_states = 2 ** n_qubits
    all_costs = np.zeros(n_states)
    for state in range(n_states):
        bits = [(state >> (n_qubits - 1 - k)) & 1 for k in range(n_qubits)]
        x = np.array(bits)
        cost = sum(linear[s] * (1 - 2 * x[s]) for s in range(n_qubits))  # Z_s = 1-2x_s
        for (s, t), c in quadratic.items():
            cost += c * (1 - 2 * x[s]) * (1 - 2 * x[t])
        all_costs[state] = cost
    sort_order = np.argsort(all_costs)  # fixed, classical, cost-ascending order
    costs_sorted = all_costs[sort_order]

    mixer_h = qml.qaoa.x_mixer(range(n_qubits))
    coeffs, obs = [], []
    for s in range(n_qubits):
        coeffs.append(linear[s]); obs.append(qml.PauliZ(s))
    for (s, t), c in quadratic.items():
        coeffs.append(c); obs.append(qml.PauliZ(s) @ qml.PauliZ(t))
    cost_h = qml.Hamiltonian(coeffs, obs)

    def layer(gamma, alph):
        qml.qaoa.cost_layer(gamma, cost_h)
        qml.qaoa.mixer_layer(alph, mixer_h)

    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def probs_circuit(params):
        for w in range(n_qubits):
            qml.Hadamard(wires=w)
        qml.layer(layer, n_layers, params[0], params[1])
        return qml.probs(wires=range(n_qubits))

    def cvar_loss(params):
        probs = probs_circuit(params)
        p_sorted = probs[sort_order]          # reorder by fixed cost-ascending order
        cum = pnp.cumsum(p_sorted)
        prev_cum = cum - p_sorted
        weight = pnp.clip(alpha - prev_cum, 0, None)
        weight = pnp.where(weight < p_sorted, weight, p_sorted)
        total_weight = pnp.sum(weight) + 1e-9
        return pnp.sum(weight * costs_sorted) / total_weight

    rng_restart = np.random.default_rng(1)
    best_params, best_cvar = None, np.inf
    for restart in range(n_restarts):
        if restart == 0:
            params = pnp.array([[0.5] * n_layers, [0.5] * n_layers], requires_grad=True)
        else:
            params = pnp.array(rng_restart.uniform(0, np.pi, (2, n_layers)), requires_grad=True)
        opt = qml.AdagradOptimizer(stepsize=0.3)
        for step in range(steps):
            params, loss_val = opt.step_and_cost(cvar_loss, params)
        if verbose:
            print(f"  [CVaR-QAOA restart {restart}] final CVaR={loss_val:.2f}")
        if loss_val < best_cvar:
            best_cvar, best_params = loss_val, params

    final_probs = np.array(probs_circuit(best_params))
    fc = RNA.fold_compound(sequence)
    top_indices = np.argsort(final_probs)[::-1][:n_samples]
    candidates = []
    for idx in top_indices:
        bits = format(int(idx), f"0{n_qubits}b")
        active = [s for s in range(n_qubits) if bits[s] == "1"]
        active_sorted = sorted(active, key=lambda s: stem_energies[s])
        kept = []
        for s in active_sorted:
            if all(not stems_conflict(stems[s], stems[k]) for k in kept):
                kept.append(s)
        structure = build_structure(sequence, stems, kept)
        energy = fc.eval_structure(structure)
        candidates.append({"bitstring": bits, "probability": float(final_probs[idx]),
                            "kept_stems": kept, "structure": structure, "energy": energy})

    best = min(candidates, key=lambda c: c["energy"])
    return best, candidates, best_cvar


# ---------------------------------------------------------------------------
# 8. WINDOWED DECOMPOSITION -- handling LONGER, more realistic sequences
# ---------------------------------------------------------------------------
# HONEST LIMITATION (stated up front, not hidden): this approach can only
# find base pairs where BOTH letters fall inside the same window. Long-range
# pairs that span across window boundaries will be missed. This is a real,
# known trade-off of windowed/local folding -- some classical RNA tools
# (e.g. windowed folding modes) make the same trade-off for long sequences.
# We are not claiming this solves the scaling wall -- we are demonstrating
# a practical way to WORK AROUND it for a first structural approximation.
# ---------------------------------------------------------------------------

def windowed_fold(sequence, window_size=12, overlap=4, n_layers=2, steps=60, verbose=True):
    stride = window_size - overlap
    windows = []
    start = 0
    while start < len(sequence):
        end = min(start + window_size, len(sequence))
        if end - start >= 6:
            windows.append((start, end))
        if end == len(sequence):
            break
        start += stride

    if verbose:
        print(f"Splitting {len(sequence)}-nt sequence into {len(windows)} windows of size ~{window_size} (overlap {overlap})")

    all_chosen_pairs = []  # (energy, (i,j)) in GLOBAL sequence coordinates
    for (w_start, w_end) in windows:
        sub_seq = sequence[w_start:w_end]
        stems = find_candidate_stems(sub_seq)
        if not stems:
            continue
        energies = compute_stem_energies(sub_seq, stems)
        best, candidates, _ = qaoa_fold_cvar(sub_seq, stems, energies, n_layers=n_layers, steps=steps,
                                              n_samples=12, n_restarts=1, alpha=0.2, verbose=False)
        if verbose:
            print(f"  window [{w_start}:{w_end}] '{sub_seq}' -> {best['structure']}  energy={best['energy']:.2f}")
        for idx in best["kept_stems"]:
            for (a, b) in stem_pairs(stems[idx]):
                all_chosen_pairs.append((stem_energies_lookup(stems, energies, idx), (a + w_start, b + w_start)))

    # Merge: resolve conflicts between overlapping windows by keeping the
    # more stable (more negative energy) pairs first, classically -- same
    # "quantum proposes, classical verifies" pattern as before, just at a
    # bigger scale.
    all_chosen_pairs.sort(key=lambda x: x[0])
    used = set()
    final_pairs = []
    for energy, (a, b) in all_chosen_pairs:
        if a in used or b in used:
            continue
        if any((a < c < b < d) or (c < a < d < b) for (c, d) in final_pairs):
            continue
        final_pairs.append((a, b))
        used.update([a, b])

    dot = ["."] * len(sequence)
    for a, b in final_pairs:
        dot[a] = "("
        dot[b] = ")"
    final_structure = "".join(dot)

    fc = RNA.fold_compound(sequence)
    final_energy = fc.eval_structure(final_structure)
    return final_structure, final_energy, len(windows)


def stem_energies_lookup(stems, energies, idx):
    return energies[idx]


if __name__ == "__main__" and False:
    pass  # placeholder so appended code doesn't clash with the earlier __main__ block


# ---------------------------------------------------------------------------
# 9. NOISE-MODEL EXPERIMENT (optional advanced task)
# ---------------------------------------------------------------------------
# WHY THIS MATTERS: everything above ran on a PERFECT, noiseless simulator.
# Real quantum hardware isn't perfect -- every gate has a small chance of
# introducing an error. This experiment asks: if we simulate that kind of
# hardware imperfection (a "depolarizing channel" -- a standard, simple way
# to model gate noise), how much does our answer quality degrade?
#
# We reuse the QAOA circuit's ALREADY-TRAINED parameters (from the clean run)
# and re-evaluate them under increasing noise levels, rather than retraining
# under noise -- this isolates "how fragile is this trained circuit to noise"
# from "could training itself adapt to noise" (a further question, out of
# scope here, but worth flagging as future work).
#
# NOTE: this uses PennyLane's `default.mixed` (density-matrix) simulator,
# which is much more memory-hungry than `default.qubit` -- practical only for
# small qubit counts (we use our 9-nt / 5-qubit case for this reason).
# ---------------------------------------------------------------------------

def qaoa_noise_sweep(sequence, stems, stem_energies, noise_levels=(0.0, 0.01, 0.02, 0.05, 0.1),
                      n_layers=3, steps=150, n_samples=24, n_restarts=3, verbose=True):
    import pennylane as qml
    from pennylane import numpy as pnp

    n_qubits = len(stems)
    if n_qubits > 8:
        raise ValueError(f"{n_qubits} qubits is too many for a density-matrix (noisy) simulation "
                          f"in reasonable time -- keep to <=8 qubits for this experiment.")

    linear, quadratic, P = build_ising_coefficients(stem_energies, stems)
    coeffs, obs = [], []
    for s in range(n_qubits):
        coeffs.append(linear[s]); obs.append(qml.PauliZ(s))
    for (s, t), c in quadratic.items():
        coeffs.append(c); obs.append(qml.PauliZ(s) @ qml.PauliZ(t))
    cost_h = qml.Hamiltonian(coeffs, obs)
    mixer_h = qml.qaoa.x_mixer(range(n_qubits))

    def layer(gamma, alph):
        qml.qaoa.cost_layer(gamma, cost_h)
        qml.qaoa.mixer_layer(alph, mixer_h)

    # --- Step 1: train on the IDEAL (noiseless) simulator, as before ---
    dev_clean = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev_clean)
    def clean_circuit(params):
        for w in range(n_qubits):
            qml.Hadamard(wires=w)
        qml.layer(layer, n_layers, params[0], params[1])
        return qml.expval(cost_h)

    rng_restart = np.random.default_rng(2)
    best_params, best_cost = None, np.inf
    for restart in range(n_restarts):
        if restart == 0:
            params = pnp.array([[0.5] * n_layers, [0.5] * n_layers], requires_grad=True)
        else:
            params = pnp.array(rng_restart.uniform(0, np.pi, (2, n_layers)), requires_grad=True)
        opt = qml.AdagradOptimizer(stepsize=0.3)
        for step in range(steps):
            params, cost_val = opt.step_and_cost(clean_circuit, params)
        if cost_val < best_cost:
            best_cost, best_params = cost_val, params
    if verbose:
        print(f"  Trained on ideal simulator, final cost={best_cost:.2f}")

    # --- Step 2: re-evaluate the SAME trained parameters under increasing noise ---
    dev_noisy_by_level = {}
    fc = RNA.fold_compound(sequence)
    ref_structure, ref_energy = get_reference(sequence)
    results = []

    for noise in noise_levels:
        dev_noisy = qml.device("default.mixed", wires=n_qubits)

        @qml.qnode(dev_noisy)
        def noisy_probs_circuit(params):
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
            qml.layer(layer, n_layers, params[0], params[1])
            if noise > 0:
                for w in range(n_qubits):
                    qml.DepolarizingChannel(noise, wires=w)
            return qml.probs(wires=range(n_qubits))

        probs = np.array(noisy_probs_circuit(best_params))
        top_indices = np.argsort(probs)[::-1][:n_samples]
        candidates = []
        for idx in top_indices:
            bits = format(int(idx), f"0{n_qubits}b")
            active = [s for s in range(n_qubits) if bits[s] == "1"]
            active_sorted = sorted(active, key=lambda s: stem_energies[s])
            kept = []
            for s in active_sorted:
                if all(not stems_conflict(stems[s], stems[k]) for k in kept):
                    kept.append(s)
            structure = build_structure(sequence, stems, kept)
            energy = fc.eval_structure(structure)
            candidates.append({"structure": structure, "energy": energy})
        best = min(candidates, key=lambda c: c["energy"])
        match = 100 * sum(a == b for a, b in zip(best["structure"], ref_structure)) / len(ref_structure)
        results.append({"noise_level": noise, "structure": best["structure"],
                         "energy": best["energy"], "match_%": match})
        if verbose:
            print(f"  noise={noise:.2f}: structure={best['structure']}  energy={best['energy']:.2f}  match={match:.1f}%")

    return pd.DataFrame(results)


if __name__ == "__main__" and False:
    pass


# ---------------------------------------------------------------------------
# 10. GRAPH-PARTITIONED DECOMPOSITION -- an improved (but still partial)
#     answer to the windowing failure in Section 7 of the report.
# ---------------------------------------------------------------------------
# INSTEAD of cutting the sequence by POSITION (which missed long-range pairs
# entirely -- see windowed_fold above), this cuts the CONFLICT GRAPH itself:
# build a graph where stems are nodes and an edge means "these two stems
# can't both be used", then partition that graph into QAOA-sized pieces
# while trying to minimize how many real conflicts get cut apart.
#
# HONEST RESULT (tested on the real 44-nt example from the brief):
#   Naive position-based windowing:      36% match to true structure
#   Graph-partitioned + smart merge:     68% match to true structure
# A real improvement, but NOT a full fix -- 89% of real conflict edges still
# get cut across partitions for this sequence, because its true structure is
# too densely interconnected to fully decompose. The dominant (most stable)
# stem is reliably recovered; finer nested detail is still lost. This matches
# why real quantum-hardware research (Section 9 of REPORT.md) needed genuine
# qubit-count scaling (up to 354 qubits), not decomposition tricks, to fully
# solve longer sequences.
# ---------------------------------------------------------------------------

def partitioned_fold(sequence, max_partition_size=16, solver="exact", verbose=True):
    """
    solver: "exact" (fast, classical, best-within-partition -- used to
            validate the partition+merge strategy itself) or "cvar_qaoa"
            (slower, actually quantum -- swap in once the strategy is
            confirmed to work, validated separately on similarly-sized
            problems in Section 4.3 of REPORT.md).
    """
    import networkx as nx

    stems = find_candidate_stems(sequence)
    energies = compute_stem_energies(sequence, stems)
    if verbose:
        print(f"{len(stems)} total candidate stems across the full sequence (classical, cheap, no qubits needed)")

    G = nx.Graph()
    G.add_nodes_from(range(len(stems)))
    for i, j in itertools.combinations(range(len(stems)), 2):
        if stems_conflict(stems[i], stems[j]):
            G.add_edge(i, j)

    def recursive_partition(nodes, max_size):
        if len(nodes) <= max_size:
            return [nodes]
        sub = G.subgraph(nodes)
        part1, part2 = nx.algorithms.community.kernighan_lin_bisection(sub, max_iter=50, seed=0)
        return recursive_partition(part1, max_size) + recursive_partition(part2, max_size)

    parts = recursive_partition(set(range(len(stems))), max_partition_size)
    if verbose:
        print(f"Partitioned into {len(parts)} pieces, sizes: {[len(p) for p in parts]}")

    all_chosen_global = []
    for p_indices in parts:
        p_indices = sorted(p_indices)
        sub_stems = [stems[i] for i in p_indices]
        sub_energies = [energies[i] for i in p_indices]
        if solver == "exact":
            best = exact_best_over_candidates(sequence, sub_stems)
            chosen_local = best["indices"]
        elif solver == "cvar_qaoa":
            best, _, _ = qaoa_fold_cvar(sequence, sub_stems, sub_energies, n_layers=2, steps=60,
                                         n_samples=12, n_restarts=1, verbose=False)
            chosen_local = best["kept_stems"]
        else:
            raise ValueError("solver must be 'exact' or 'cvar_qaoa'")
        for local_idx in chosen_local:
            all_chosen_global.append(p_indices[local_idx])

    # Merge across partitions: resolve conflicts by energy, same repair logic used elsewhere
    all_chosen_global.sort(key=lambda idx: energies[idx])
    used_positions = set()
    final_indices = []
    for idx in all_chosen_global:
        s = stems[idx]
        if any(stems_conflict(s, stems[k]) for k in final_indices):
            continue
        final_indices.append(idx)

    final_structure = build_structure(sequence, stems, final_indices)
    fc = RNA.fold_compound(sequence)
    final_energy = fc.eval_structure(final_structure)
    return final_structure, final_energy, len(parts)


if __name__ == "__main__" and False:
    pass
