"""
Chapter 8: The Coded Coupon Collector Problem, Random Access, and File Retrieval.

Based on "Coding Theory Meets Molecular Biology" (Daniella Bar-Lev, Fall 2026):
  - Sec. 8.1: Classical coupon collector E[D_m] = n(H_n - H_{n-m}) (Prop. 8.2),
              Pr(D_n <= t) inclusion-exclusion (eq. 8.4)
  - Sec. 8.2: Full recovery rank criterion (Prop. 8.5), MDS optimality
              E[T_full] >= n(H_n - H_{n-k}) (Theorem 8.7), Pr(|S_t| = s) (eq. 8.10)
  - Sec. 8.3: Single-symbol recovery criterion e_i in <G_S> (Prop. 8.9),
              exact subset expectation (Theorem 8.11), recovery balance
              sum_j E[tau_tilde_j(G)] = n*k (Theorem 8.14), general lower bound
              (Theorem 8.17)
  - Sec. 8.4: File retrieval E_i, file-dedicated MDS (Prop. 8.18), hyperbolic bound
              sum_i s_i / E_i <= 1 (Prop. 8.19), systematic global MDS (eq. 8.26),
              Vlachos-Bar-Lev mixed-column bound (p. 117)
  - Sec. 8.5: Nonuniform abundance (eq. 8.28), errors-and-erasures threshold (p. 119),
              demand-weighted objective sum_i lambda_i E_i (p. 120)
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Sec. 8.1 & 8.2: Classical Coupon Collector & Full Recovery
# ---------------------------------------------------------------------------

def harmonic_number(r: int) -> float:
    """Return H_r = sum_{j=1}^r 1/j with H_0 = 0."""
    if r < 0:
        raise ValueError("r must be >= 0")
    return sum(1.0 / j for j in range(1, r + 1))


def classical_cc_expectation(n: int, m: int | None = None) -> float:
    """Return E[D_m] = n * (H_n - H_{n-m}) (Proposition 8.2)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    target = n if m is None else m
    if not (0 <= target <= n):
        raise ValueError(f"m={target} must satisfy 0 <= m <= n={n}")
    return n * (harmonic_number(n) - harmonic_number(n - target))


def classical_cc_success_prob(n: int, t: int) -> float:
    """Return exact Pr(D_n <= t) via inclusion-exclusion (eq. 8.4)."""
    if n < 1 or t < 0:
        raise ValueError("Require n >= 1, t >= 0")
    total = 0.0
    for a in range(n + 1):
        term = comb(n, a) * ((1.0 - a / n) ** t)
        total += term if a % 2 == 0 else -term
    return total


def mds_full_recovery_expectation(n: int, k: int) -> float:
    """Return E[T_full(G_MDS)] = n * (H_n - H_{n-k}) (Theorem 8.7)."""
    if not (1 <= k <= n):
        raise ValueError("Require 1 <= k <= n")
    return n * (harmonic_number(n) - harmonic_number(n - k))


def distinct_indices_pmf(n: int, t: int, s: int) -> float:
    """Return exact Pr(|S_t| = s) for uniform sampling with replacement (eq. 8.10)."""
    if not (0 <= s <= n) or t < 0:
        raise ValueError("Require 0 <= s <= n and t >= 0")
    if t == 0:
        return 1.0 if s == 0 else 0.0
    if s == 0:
        return 0.0
    denom = float(n**t)
    inner = 0.0
    for a in range(s + 1):
        term = comb(s, a) * ((s - a) ** t)
        inner += term if a % 2 == 0 else -term
    return comb(n, s) * inner / denom


def mds_full_recovery_failure_prob(n: int, k: int, t: int) -> float:
    """Return exact Pr(T_full(G_MDS) > t) = sum_{s=0}^{k-1} Pr(|S_t| = s) (p. 105)."""
    return sum(distinct_indices_pmf(n, t, s) for s in range(k))


# ---------------------------------------------------------------------------
# GF(2) Linear-Algebra Core (shared by all GF(2) retrieval experiments)
# ---------------------------------------------------------------------------

def cols_to_masks(G: np.ndarray) -> list[int]:
    """Pack each column of binary matrix G (shape k x n) into a Python int bitmask."""
    k, n = G.shape
    masks: list[int] = []
    for j in range(n):
        m = 0
        for i in range(k):
            if int(G[i, j]) & 1:
                m |= 1 << i
        masks.append(m)
    return masks


def matrix_rank_gf2(col_masks: Sequence[int]) -> int:
    """Compute rank over F_2 of column bitmasks via incremental XOR basis."""
    basis: dict[int, int] = {}
    for cm in col_masks:
        x = cm
        while x:
            msb = x.bit_length() - 1
            if msb in basis:
                x ^= basis[msb]
            else:
                basis[msb] = x
                break
    return len(basis)


def recoverable_coords_mask(col_masks: Sequence[int], k: int) -> int:
    """
    Return bitmask of coordinates r in [0, k-1] where e_r in <G_S> over F_2
    (Proposition 8.9). Uses RREF on [G_S | I_k].
    """
    m = len(col_masks)
    if m == 0:
        return 0

    rows = [0] * k
    rhs = [1 << i for i in range(k)]
    for j, cm in enumerate(col_masks):
        bit_j = 1 << j
        x = cm
        while x:
            lsb = x & -x
            i = lsb.bit_length() - 1
            rows[i] |= bit_j
            x ^= lsb

    pivot_row = 0
    for j in range(m):
        if pivot_row >= k:
            break
        bit_j = 1 << j
        found = -1
        for i in range(pivot_row, k):
            if rows[i] & bit_j:
                found = i
                break
        if found == -1:
            continue
        if found != pivot_row:
            rows[pivot_row], rows[found] = rows[found], rows[pivot_row]
            rhs[pivot_row], rhs[found] = rhs[found], rhs[pivot_row]
        pr_val = rows[pivot_row]
        pr_rhs = rhs[pivot_row]
        for i in range(k):
            if i != pivot_row and (rows[i] & bit_j):
                rows[i] ^= pr_val
                rhs[i] ^= pr_rhs
        pivot_row += 1

    forbidden = 0
    for i in range(pivot_row, k):
        forbidden |= rhs[i]
    return (~forbidden) & ((1 << k) - 1)


def is_vector_in_span_gf2(col_masks: Sequence[int], target_mask: int) -> bool:
    """Return True iff `target_mask` lies in <col_masks> over F_2."""
    basis: dict[int, int] = {}
    for cm in col_masks:
        x = cm
        while x:
            msb = x.bit_length() - 1
            if msb in basis:
                x ^= basis[msb]
            else:
                basis[msb] = x
                break
    x = target_mask
    while x:
        msb = x.bit_length() - 1
        if msb in basis:
            x ^= basis[msb]
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# Sec. 8.3 & 8.4: Exact Recovery Expectations, Recovery Balance, Hyperbolic Bound
# ---------------------------------------------------------------------------

def exact_target_recovery_expectation_gf2(G: np.ndarray, target_mask: int) -> float:
    """
    Compute exact E[tau_target(G)] under uniform sampling with replacement
    using Theorem 8.11 (eq. 8.15), where `target_mask` is either a single bit
    (1 << i, for u_i) or a multi-bit file mask (for F_i) or a column mask g_j.
    Requires n to be small enough to enumerate subsets (e.g. n <= 18).
    """
    k, n = G.shape
    col_masks = cols_to_masks(G)
    if target_mask == 0:
        return 0.0

    # Check whether target is a single basis vector / file subspace or a general vector g_j.
    # Use general vector check when target_mask has >1 bits AND we want subspace inclusion vs single vector:
    # For a single column g_j, g_j in <G_S>; for a file F_i, all e_r in F_i must lie in <G_S>.
    total_sub = 0.0
    for s in range(1, n):
        alpha_s = 0
        for idxs in combinations(range(n), s):
            sub_cols = [col_masks[idx] for idx in idxs]
            rec = recoverable_coords_mask(sub_cols, k)
            if (rec & target_mask) == target_mask:
                alpha_s += 1
        total_sub += alpha_s / comb(n - 1, s)
    return n * harmonic_number(n) - total_sub


def exact_encoded_symbol_recovery_expectations_gf2(G: np.ndarray) -> list[float]:
    """
    Compute exact [E[tau_tilde_1(G)], ..., E[tau_tilde_n(G)]] under uniform
    sampling (Theorem 8.14: their sum always equals n * k for rank-k G).
    """
    _, n = G.shape
    col_masks = cols_to_masks(G)
    out: list[float] = []
    nhn = n * harmonic_number(n)
    for j in range(n):
        gj = col_masks[j]
        if gj == 0:
            out.append(0.0)
            continue
        total_sub = 0.0
        for s in range(1, n):
            alpha_s = 0
            for idxs in combinations(range(n), s):
                if j in idxs or is_vector_in_span_gf2([col_masks[idx] for idx in idxs], gj):
                    alpha_s += 1
            total_sub += alpha_s / comb(n - 1, s)
        out.append(nhn - total_sub)
    return out


def random_access_lower_bound(n: int, k: int) -> float:
    """
    Theorem 8.17 lower bound on T_avg(G) (and T_max(G)):
        (n / k) * sum_{s=0}^{k-1} (k - s) / (n - s).
    """
    if not (1 <= k <= n):
        raise ValueError("Require 1 <= k <= n")
    return (n / k) * sum((k - s) / (n - s) for s in range(k))


def file_dedicated_mds_expectation(n: int, n_i: int, s_i: int) -> float:
    """
    Proposition 8.18 (eq. 8.24): expected recovery time for file i of size s_i
    allocated n_i coordinates out of n using an [n_i, s_i] MDS block:
        E_i = n * (H_{n_i} - H_{n_i - s_i}).
    """
    if not (1 <= s_i <= n_i <= n):
        raise ValueError("Require 1 <= s_i <= n_i <= n")
    return n * (harmonic_number(n_i) - harmonic_number(n_i - s_i))


def systematic_global_mds_expectation(n: int, k: int, s_i: int) -> float:
    """
    Equation (8.26): expected recovery time for file i of size s_i under a
    systematic global [n, k] MDS code:
        E_i = n * sum_{r=0}^{k-1} (1 / (n - r)) * (1 - C(n - s_i, r - s_i) / C(n, r)).
    """
    if not (1 <= s_i <= k <= n):
        raise ValueError("Require 1 <= s_i <= k <= n")
    total = 0.0
    for r in range(k):
        alpha_r = comb(n - s_i, r - s_i) if r >= s_i else 0
        total += (1.0 / (n - r)) * (1.0 - alpha_r / comb(n, r))
    return n * total


def hyperbolic_bound_lhs(file_sizes: Sequence[int], expectations: Sequence[float]) -> float:
    """Return sum_{i=1}^f s_i / E_i (Proposition 8.19, eq. 8.25)."""
    if len(file_sizes) != len(expectations):
        raise ValueError("file_sizes and expectations must have equal length")
    return sum(s / e for s, e in zip(file_sizes, expectations) if e > 0)


def count_mixed_columns(G: np.ndarray, file_sizes: Sequence[int]) -> int:
    """
    Count columns of G whose projections onto at least two file subspaces F_i
    are nonzero (Vlachos-Bar-Lev [VBL26], p. 117).
    """
    col_masks = cols_to_masks(G)
    file_masks: list[int] = []
    pos = 0
    for s in file_sizes:
        file_masks.append(((1 << s) - 1) << pos)
        pos += s
    mixed = 0
    for cm in col_masks:
        touched = sum(1 for fm in file_masks if (cm & fm) != 0)
        if touched >= 2:
            mixed += 1
    return mixed


def vbl_mixed_column_threshold(k: int) -> float:
    """
    Vlachos-Bar-Lev [VBL26] mixed-column threshold (k - 2) / 2 (p. 117):
    when f=2 and mixed columns <= (k-2)/2 in a systematic linear code without
    zero columns, s_1/E_1 + s_2/E_2 <= 1 still holds.
    """
    return (k - 2) / 2.0


def nonuniform_cc_expectation(probs: Sequence[float]) -> float:
    """
    Exact expected coupon collection time under nonuniform probabilities p_j > 0
    using inclusion-exclusion (eq. 8.28). Suitable for small n (<= 18).
    """
    n = len(probs)
    if n == 0 or any(p <= 0 for p in probs):
        raise ValueError("All probabilities must be > 0")
    total = 0.0
    for mask in range(1, 1 << n):
        p_a = sum(probs[j] for j in range(n) if (mask & (1 << j)))
        sign = 1.0 if (mask.bit_count() % 2 == 1) else -1.0
        total += sign / p_a
    return total


def errors_and_erasures_correctable(erasures: int, errors: int, n: int, k: int) -> bool:
    """Check [n, k] MDS errors-and-erasures condition e + 2b <= n - k (Sec. 8.5.2)."""
    return erasures + 2 * errors <= n - k


# ---------------------------------------------------------------------------
# Consolidated Generator-Matrix Builders & Monte Carlo Simulator
# ---------------------------------------------------------------------------

def hamilton_apportion(total: int, weights: Sequence[float]) -> list[int]:
    """Apportion non-negative integer `total` proportionally to `weights` (largest remainder)."""
    if total <= 0:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0:
        base, rem = divmod(total, len(weights))
        return [base + (1 if i < rem else 0) for i in range(len(weights))]
    exact = [total * w / w_sum for w in weights]
    floors = [int(np.floor(x)) for x in exact]
    rem = total - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: exact[i] - floors[i], reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    return floors


def block_parity_cols(
    k: int,
    start: int,
    size: int,
    n_extra: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_extra` non-zero F_2 parity columns supported on [start, start + size)."""
    cols: list[np.ndarray] = []
    if n_extra <= 0 or size <= 0:
        return cols
    seen: set[tuple[int, ...]] = set()
    if size >= 2:
        c = np.zeros(k, dtype=np.int8)
        c[start : start + size] = 1
        cols.append(c)
        seen.add(tuple(int(v) for v in c[start : start + size]))
    max_unique = max(0, (1 << size) - 1 - size)
    while len(cols) < n_extra:
        vec = rng.integers(0, 2, size=size, dtype=np.int8)
        if int(vec.sum()) < 2 and size >= 2:
            i1, i2 = rng.choice(size, size=2, replace=False)
            vec[i1] = 1
            vec[i2] = 1
        if int(vec.sum()) == 0:
            vec[0] = 1
        key = tuple(int(v) for v in vec)
        if len(seen) < max_unique and key in seen:
            continue
        seen.add(key)
        c = np.zeros(k, dtype=np.int8)
        c[start : start + size] = vec
        cols.append(c)
    return cols


def mixed_parity_cols(
    k: int,
    ranges: Sequence[tuple[int, int]],
    active_files: Sequence[int],
    n_mixed: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_mixed` F_2 columns with nonzero support in all `active_files`."""
    cols: list[np.ndarray] = []
    if n_mixed <= 0 or len(active_files) < 2:
        return cols
    seen: set[tuple[int, ...]] = set()
    c_all = np.zeros(k, dtype=np.int8)
    for fi in active_files:
        s, e = ranges[fi]
        c_all[s:e] = 1
    cols.append(c_all)
    seen.add(tuple(int(v) for v in c_all))

    max_unique = 1
    for fi in active_files:
        s, e = ranges[fi]
        max_unique *= (1 << (e - s)) - 1

    while len(cols) < n_mixed:
        c = np.zeros(k, dtype=np.int8)
        for fi in active_files:
            s, e = ranges[fi]
            size = e - s
            vec = rng.integers(0, 2, size=size, dtype=np.int8)
            if int(vec.sum()) == 0:
                vec[rng.integers(0, size)] = 1
            c[s:e] = vec
        key = tuple(int(v) for v in c)
        if len(seen) < max_unique and key in seen:
            continue
        seen.add(key)
        cols.append(c)
    return cols


def build_file_generator_matrix(
    file_sizes: Sequence[int],
    lambdas: Sequence[float],
    n: int,
    encoding_mode: str,
    shared_strands: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """
    Build systematic k x n generator matrix G over F_2 and per-column file weights.
    Supports: 'individual', 'demand_weighted', 'size_proportional', 'together',
    'hybrid', and 'temperature_tiered'.
    """
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= sum(file_sizes) ({k})")
    ranges: list[tuple[int, int]] = []
    pos = 0
    for s in file_sizes:
        ranges.append((pos, pos + s))
        pos += s

    rng = np.random.default_rng(seed + 1000003)
    cols: list[np.ndarray] = []
    col_weights: list[float] = []

    for fi, (s, e) in enumerate(ranges):
        for r in range(s, e):
            vec = np.zeros(k, dtype=np.int8)
            vec[r] = 1
            cols.append(vec)
            col_weights.append(lambdas[fi])

    extra = n - k
    all_files = list(range(f))
    mode = encoding_mode.strip().lower()

    if mode == "individual":
        alloc = hamilton_apportion(extra, [1.0] * f)
        for fi, (s, e) in enumerate(ranges):
            pcols = block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
    elif mode == "size_proportional":
        alloc = hamilton_apportion(extra, [float(s) for s in file_sizes])
        for fi, (s, e) in enumerate(ranges):
            pcols = block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
    elif mode == "demand_weighted":
        alloc = hamilton_apportion(extra, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
    elif mode == "together":
        mcols = mixed_parity_cols(k, ranges, all_files, extra, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))
    elif mode == "hybrid":
        n_mixed = max(0, min(extra, shared_strands if shared_strands >= 0 else extra // 2))
        rem = extra - n_mixed
        alloc = hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        mcols = mixed_parity_cols(k, ranges, all_files, n_mixed, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))
    elif mode == "temperature_tiered":
        n_mixed = max(0, min(extra, shared_strands if shared_strands >= 0 else extra // 3))
        rem = extra - n_mixed
        threshold = 1.0 / f
        hot_files = [i for i, lam in enumerate(lambdas) if lam > threshold]
        if not hot_files:
            hot_files = [int(np.argmax(lambdas))]
        tier_weights = [lambdas[i] * (2.0 if i in hot_files else 1.0) for i in range(f)]
        alloc = hamilton_apportion(rem, tier_weights)
        for fi, (s, e) in enumerate(ranges):
            pcols = block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        mcols = mixed_parity_cols(k, ranges, all_files, n_mixed, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))
    else:
        raise ValueError(f"Unsupported encoding_mode: {encoding_mode!r}")

    return np.column_stack(cols), col_weights


def simulate_file_recovery(
    G: np.ndarray,
    file_sizes: Sequence[int],
    probs: Sequence[float] | np.ndarray | None = None,
    trials: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    Monte Carlo simulation of coded coupon collection for file retrieval (Sec. 8.4).
    Returns array `tau` of shape (f, trials) containing recovery read counts per file.
    """
    k, n = G.shape
    f = len(file_sizes)
    col_masks = cols_to_masks(G)

    file_masks: list[int] = []
    pos = 0
    for s in file_sizes:
        file_masks.append(((1 << s) - 1) << pos)
        pos += s

    uniform = probs is None
    if not uniform:
        p_arr = np.asarray(probs, dtype=np.float64)
        cdf = np.cumsum(p_arr / p_arr.sum())
        cdf[-1] = 1.0

    span_cache: dict[int, int] = {0: 0}
    rng = np.random.default_rng(seed)
    tau = np.empty((f, trials), dtype=np.int64)
    all_done = (1 << f) - 1

    for t in range(trials):
        seen_idx_mask = 0
        seen_cols: list[int] = []
        done_bits = 0
        steps = 0
        while done_bits != all_done:
            if uniform:
                j = int(rng.integers(0, n))
            else:
                j = int(np.searchsorted(cdf, rng.random(), side="right"))
                if j >= n:
                    j = n - 1
            steps += 1
            bit = 1 << j
            if not (seen_idx_mask & bit):
                seen_idx_mask |= bit
                seen_cols.append(col_masks[j])
                rec = span_cache.get(seen_idx_mask)
                if rec is None:
                    rec = recoverable_coords_mask(seen_cols, k)
                    span_cache[seen_idx_mask] = rec
                for fi in range(f):
                    fbit = 1 << fi
                    if not (done_bits & fbit) and (rec & file_masks[fi]) == file_masks[fi]:
                        tau[fi, t] = steps
                        done_bits |= fbit
    return tau
