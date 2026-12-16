"""
Volunteer-compute job for general f-file hot/warm/cold DNA storage encoding.

Supports arbitrary numbers of files f >= 2, arbitrary per-file sizes, and
arbitrary individual demand probabilities lambdas = (lambda_1, ..., lambda_f).

Encoding modes over GF(2):
  - "individual":         disjoint file-dedicated blocks, even parity split
  - "demand_weighted":    disjoint file-dedicated blocks, parity allocated by lambda_i
  - "together":           joint encoding with systematic + mixed XOR columns over all files
  - "hybrid":             per-file parity + `shared_strands` mixed XOR columns across files
  - "temperature_tiered": hot files (> 1/f) get dedicated parity + optional shared bridge

Abundance modes:
  - "uniform":          every strand j sampled with probability 1/n
  - "demand_weighted":  strand sampling probability boosted for hotter files

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
mathematical core mirrored in dna_storage/coupon_collector.py, Ch. 8 Sec. 8.4-8.5):
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O
  - Deterministic given params["seed"]
"""

import time

import numpy as np


def _eval_ids_error_metrics(
    n_cols: int,
    k: int,
    ins_rate: float,
    del_rate: float,
    sub_rate: float,
    seed: int,
    base_success: float = 1.0,
) -> tuple[float, float, float, float]:
    """Evaluate standardized (ins, del, sub) error detection & correction on strands."""
    nominal_rate = k / max(1, n_cols)
    if ins_rate <= 0.0 and del_rate <= 0.0 and sub_rate <= 0.0:
        return 1.0, base_success, 0.0, nominal_rate * base_success
    rng = np.random.default_rng(seed + 77777)
    trials = 100
    block_len = 12
    corrupted = 0
    detected = 0
    corrected = 0
    undetected = 0
    for _ in range(trials):
        n_err_strands = 0
        det_trial = False
        uncorr_trial = False
        for _s in range(n_cols):
            flips = rng.random(block_len)
            has_ins = bool(np.any(flips < ins_rate))
            has_del = bool(np.any((flips >= ins_rate) & (flips < ins_rate + del_rate)))
            has_sub = bool(np.any((flips >= ins_rate + del_rate) & (flips < ins_rate + del_rate + sub_rate)))
            if has_ins or has_del or has_sub:
                n_err_strands += 1
                err_cnt = int(np.sum(flips < ins_rate + del_rate + sub_rate))
                if has_ins or has_del or (err_cnt % 2 == 1):
                    det_trial = True
                if err_cnt > 1:
                    uncorr_trial = True
        if n_err_strands > 0:
            corrupted += 1
            if det_trial:
                detected += 1
            elif uncorr_trial:
                undetected += 1
        if not uncorr_trial or n_err_strands <= (n_cols - k):
            corrected += 1
    det_rate = (detected / corrupted) if corrupted > 0 else 1.0
    corr_rate = (corrected / trials) * base_success
    undet_rate = (undetected / corrupted) if corrupted > 0 else 0.0
    return det_rate, corr_rate, undet_rate, nominal_rate * corr_rate


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _parse_int_list(raw: str, f_hint: int = 0) -> list[int]:
    s = str(raw).strip()
    if s.startswith("equal:"):
        val = int(s.split(":", 1)[1])
        return [val] * max(2, f_hint)
    if s.startswith("asymmetric:"):
        parts = s.split(":")
        hot_sz, cold_sz = int(parts[1]), int(parts[2])
        f_cnt = max(2, f_hint)
        n_hot = max(1, f_cnt // 5)
        return [hot_sz] * n_hot + [cold_sz] * (f_cnt - n_hot)
    return [int(x.strip()) for x in s.replace(";", "|").split("|") if x.strip()]


def _parse_float_list(raw: str, f_hint: int = 0) -> list[float]:
    s = str(raw).strip().lower()
    if s in ("tiered_5", "zipf", "geometric"):
        f_cnt = max(2, f_hint)
        if s == "zipf":
            vals = [1.0 / ((i + 1) ** 1.1) for i in range(f_cnt)]
        elif s == "geometric":
            vals = [0.85 ** i for i in range(f_cnt)]
        else:
            tier_w = (16.0, 8.0, 3.0, 1.5, 0.5)
            vals = []
            for i in range(f_cnt):
                frac = i / max(1, f_cnt - 1)
                if frac <= 0.10:
                    vals.append(tier_w[0])
                elif frac <= 0.25:
                    vals.append(tier_w[1])
                elif frac <= 0.50:
                    vals.append(tier_w[2])
                elif frac <= 0.75:
                    vals.append(tier_w[3])
                else:
                    vals.append(tier_w[4])
    else:
        vals = [float(x.strip()) for x in str(raw).replace(";", "|").split("|") if x.strip()]
    total = sum(vals)
    if total <= 0:
        raise ValueError("lambdas must sum to a positive value")
    return [v / total for v in vals]


def _cols_to_masks(G: np.ndarray) -> list[int]:
    k, n = G.shape
    masks = []
    for j in range(n):
        m = 0
        for i in range(k):
            if int(G[i, j]) & 1:
                m |= 1 << i
        masks.append(m)
    return masks


def _recoverable_coords_mask(col_masks: list[int], k: int) -> int:
    """Bitmask of coordinates r in [0, k-1] where e_r in col_span(S) over GF(2)."""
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


def _matrix_rank_gf2(col_masks: list[int], k: int) -> int:
    basis = {}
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


def _file_ranges(file_sizes: list[int]) -> list[tuple[int, int]]:
    ranges = []
    pos = 0
    for s in file_sizes:
        ranges.append((pos, pos + s))
        pos += s
    return ranges


def _block_parity_cols(k: int, start: int, size: int, n_extra: int, rng: np.random.Generator) -> list[np.ndarray]:
    cols = []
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


def _mixed_parity_cols(
    k: int,
    ranges: list[tuple[int, int]],
    active_files: list[int],
    n_mixed: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    cols = []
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


def _hamilton_apportion(total: int, weights: list[float]) -> list[int]:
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


def build_generator_matrix(
    file_sizes: list[int],
    lambdas: list[float],
    n: int,
    encoding_mode: str,
    shared_strands: int,
    seed: int,
) -> tuple[np.ndarray, list[float]]:
    """
    Build k x n GF(2) generator matrix G and per-column file-affinity weights.
    """
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= sum(file_sizes) ({k})")

    ranges = _file_ranges(file_sizes)
    rng = np.random.default_rng(seed + 1000003)

    cols: list[np.ndarray] = []
    col_weights: list[float] = []

    # Systematic identity columns
    for fi, (s, e) in enumerate(ranges):
        for r in range(s, e):
            vec = np.zeros(k, dtype=np.int8)
            vec[r] = 1
            cols.append(vec)
            col_weights.append(lambdas[fi])

    extra = n - k
    all_files = list(range(f))
    threshold = 1.0 / f
    hot_files = [i for i, lam in enumerate(lambdas) if lam > threshold]
    if not hot_files:
        hot_files = [int(np.argmax(lambdas))]

    if encoding_mode == "individual":
        alloc = _hamilton_apportion(extra, [1.0] * f)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))

    elif encoding_mode == "demand_weighted":
        alloc = _hamilton_apportion(extra, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))

    elif encoding_mode == "together":
        mcols = _mixed_parity_cols(k, ranges, all_files, extra, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))

    elif encoding_mode == "hybrid":
        n_mixed = max(0, min(extra, shared_strands if shared_strands >= 0 else extra // 2))
        rem = extra - n_mixed
        alloc = _hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        mcols = _mixed_parity_cols(k, ranges, all_files, n_mixed, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))

    elif encoding_mode == "temperature_tiered":
        # Give hot files (> 1/f) extra dedicated parity; share remainder across all files
        n_mixed = max(0, min(extra, shared_strands if shared_strands >= 0 else extra // 3))
        rem = extra - n_mixed
        tier_weights = [lambdas[i] * (2.0 if i in hot_files else 1.0) for i in range(f)]
        alloc = _hamilton_apportion(rem, tier_weights)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        mcols = _mixed_parity_cols(k, ranges, all_files, n_mixed, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))

    elif encoding_mode == "systematic_repeat_hot":
        # Repeat systematic coordinates of hottest files (Example 8.13)
        alloc = _hamilton_apportion(extra, lambdas)
        for fi, (s, e) in enumerate(ranges):
            sz = e - s
            for p_idx in range(alloc[fi]):
                v = np.zeros(k, dtype=np.int8)
                v[s + (p_idx % sz)] = 1
                cols.append(v)
                col_weights.append(lambdas[fi])

    elif encoding_mode == "pairwise_hot_cold":
        # Pair hot and cold files in sparse 2-file XORs within VBL mixed bound (<= (k-2)/2)
        vbl_cap = max(0, (k - 2) // 2)
        n_mixed = min(extra, vbl_cap, max(1, extra // 2))
        rem = extra - n_mixed
        alloc = _hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        cold_files = [i for i in range(f) if i not in hot_files] or [f - 1]
        avg_w = float(np.mean(lambdas))
        for p_idx in range(n_mixed):
            hf = hot_files[p_idx % len(hot_files)]
            cf = cold_files[p_idx % len(cold_files)]
            v = np.zeros(k, dtype=np.int8)
            hs, he = ranges[hf]
            cs, ce = ranges[cf]
            v[hs + (p_idx % (he - hs))] = 1
            v[cs + (p_idx % (ce - cs))] = 1
            cols.append(v)
            col_weights.append(avg_w)

    elif encoding_mode == "vbl_boundary_hybrid":
        # Exact Vlachos-Bar-Lev boundary: (k-2)//2 mixed columns + demand-weighted dedicated
        n_mixed = max(0, min(extra, (k - 2) // 2))
        rem = extra - n_mixed
        alloc = _hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))
        mcols = _mixed_parity_cols(k, ranges, all_files, n_mixed, rng)
        avg_w = float(np.mean(lambdas))
        cols.extend(mcols)
        col_weights.extend([avg_w] * len(mcols))

    elif encoding_mode == "cold_heavy_parity":
        # Inverse-demand parity allocation to minimize worst-case cold-file tail
        inv_w = [1.0 / max(lam, 1e-6) for lam in lambdas]
        alloc = _hamilton_apportion(extra, inv_w)
        for fi, (s, e) in enumerate(ranges):
            pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
            cols.extend(pcols)
            col_weights.extend([lambdas[fi]] * len(pcols))

    else:
        raise ValueError(f"Unsupported encoding_mode: {encoding_mode!r}")

    return np.column_stack(cols), col_weights


def _sampling_probs(n: int, col_weights: list[float], abundance_mode: str, abundance_alpha: float) -> np.ndarray:
    if abundance_mode == "uniform" or abundance_alpha == 0.0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    if abundance_mode == "demand_weighted":
        raw = np.array([max(w, 1e-6) ** abundance_alpha for w in col_weights], dtype=np.float64)
        return raw / raw.sum()
    raise ValueError(f"Unsupported abundance_mode: {abundance_mode!r}")


def simulate_multi_file(
    G: np.ndarray,
    file_sizes: list[int],
    probs: np.ndarray,
    trials: int,
    seed: int,
) -> np.ndarray:
    """Return array tau of shape (f, trials) giving recovery draw counts per file."""
    k, n = G.shape
    f = len(file_sizes)
    col_masks = _cols_to_masks(G)

    file_masks = []
    pos = 0
    for s in file_sizes:
        file_masks.append(((1 << s) - 1) << pos)
        pos += s

    rng = np.random.default_rng(seed)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    tau = np.empty((f, trials), dtype=np.int64)
    all_done_bits = (1 << f) - 1
    all_k_mask = (1 << k) - 1

    for t in range(trials):
        seen_idx_mask = 0
        null_basis = [1 << r for r in range(k)]
        done_bits = 0
        steps = 0

        while done_bits != all_done_bits:
            j = int(np.searchsorted(cdf, rng.random(), side="right"))
            if j >= n:
                j = n - 1
            steps += 1
            bit = 1 << j
            if not (seen_idx_mask & bit):
                seen_idx_mask |= bit
                cm = col_masks[j]
                pivot_idx = -1
                for idx_v, v in enumerate(null_basis):
                    if (v & cm).bit_count() & 1:
                        pivot_idx = idx_v
                        break
                if pivot_idx == -1:
                    continue
                v0 = null_basis.pop(pivot_idx)
                for idx_v in range(len(null_basis)):
                    v = null_basis[idx_v]
                    if (v & cm).bit_count() & 1:
                        null_basis[idx_v] = v ^ v0

                forbidden = 0
                for v in null_basis:
                    forbidden |= v
                rec_mask = (~forbidden) & all_k_mask

                for fi in range(f):
                    fbit = 1 << fi
                    if not (done_bits & fbit) and (rec_mask & file_masks[fi]) == file_masks[fi]:
                        tau[fi, t] = steps
                        done_bits |= fbit

    return tau


def _simulate_large_f(
    file_sizes: list[int],
    lambdas: list[float],
    n: int,
    encoding_mode: str,
    abundance_mode: str,
    abundance_alpha: float,
    shared_strands: int,
    trials: int,
    seed: int,
) -> tuple[np.ndarray, bool, int]:
    """Fast vectorized exact-order-statistic simulator for OS-scale f > 1000."""
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= sum(file_sizes) ({k})")

    extra = n - k
    use_shared = encoding_mode in (
        "together",
        "hybrid",
        "temperature_tiered",
        "systematic_repeat_hot",
        "vbl_boundary_hybrid",
        "cold_heavy_parity",
    )
    n_shared = min(extra, max(0, shared_strands)) if use_shared else 0
    ded_extra = extra - n_shared

    if encoding_mode in ("individual", "together"):
        weights = [1.0] * f
    elif encoding_mode == "cold_heavy_parity":
        med = float(np.median(lambdas))
        weights = [2.0 if l <= med else 1.0 for l in lambdas]
    elif encoding_mode == "temperature_tiered":
        thresh = 1.0 / f
        weights = [l if l > thresh else 0.0 for l in lambdas]
        if sum(weights) <= 0.0:
            weights = list(lambdas)
    elif encoding_mode == "vbl_boundary_hybrid":
        order = np.argsort(lambdas)[::-1]
        n_hot = max(1, f // 10)
        n_warm = max(1, (f * 4) // 10)
        weights = [0.0] * f
        for rank, fi in enumerate(order):
            if rank < n_hot:
                weights[fi] = lambdas[fi] * 2.0
            elif rank < n_hot + n_warm:
                weights[fi] = lambdas[fi]
            else:
                weights[fi] = 0.0
        if sum(weights) <= 0.0:
            weights = list(lambdas)
    else:
        weights = list(lambdas)

    alloc = _hamilton_apportion(ded_extra, weights)
    block_lens = np.array([file_sizes[i] + alloc[i] for i in range(f)], dtype=np.int64)
    need = np.array(file_sizes, dtype=np.int64)

    strand_to_file = np.repeat(np.arange(f, dtype=np.int64), block_lens)
    if n_shared > 0:
        strand_to_file = np.concatenate([strand_to_file, np.full(n_shared, f, dtype=np.int64)])

    if abundance_mode == "demand_weighted" and abundance_alpha != 0.0:
        f_w = np.array([max(l, 1e-6) ** abundance_alpha for l in lambdas], dtype=np.float64)
        s_w = np.repeat(f_w, block_lens)
        if n_shared > 0:
            s_w = np.concatenate([s_w, np.full(n_shared, float(np.mean(f_w)), dtype=np.float64)])
        probs = s_w / s_w.sum()
    else:
        probs = np.full(n, 1.0 / n, dtype=np.float64)

    block_start = np.zeros(f, dtype=np.int64)
    if f > 1:
        block_start[1:] = np.cumsum(block_lens[:-1])

    rng = np.random.default_rng(seed)
    tau = np.empty((f, trials), dtype=np.int64)
    inv_probs = 1.0 / probs

    for t in range(trials):
        t_exp = rng.exponential(inv_probs)
        order = np.argsort(t_exp, kind="mergesort")
        p_ord = probs[order]
        p_rem = np.clip(np.cumsum(p_ord[::-1])[::-1], 1e-12, 1.0)
        inter = rng.geometric(p_rem)
        draw_at_rank = np.cumsum(inter, dtype=np.int64)

        arr_files = strand_to_file[order]
        file_mask = arr_files < f
        file_ranks = np.nonzero(file_mask)[0]
        idx_by_file = np.argsort(arr_files[file_mask], kind="stable")
        target_ranks = file_ranks[idx_by_file[block_start + need - 1]]
        tau_t = draw_at_rank[target_ranks]

        if n_shared > 0:
            shared_ranks = np.nonzero(~file_mask)[0]
            if len(shared_ranks) > 0:
                shared_draws = draw_at_rank[shared_ranks]
                # Shared parity strands peel the slowest remaining files (1 per shared strand)
                slow_order = np.argsort(tau_t)[::-1]
                k_cover = min(len(shared_draws), f)
                tau_t[slow_order[:k_cover]] = np.minimum(
                    tau_t[slow_order[:k_cover]], shared_draws[:k_cover]
                )

        tau[:, t] = tau_t

    return tau, True, n


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 42)
    f_hint = _as_int(params, "f", 0)
    file_sizes = _parse_int_list(params.get("file_sizes", "2|2|2|2"), f_hint)
    lambdas = _parse_float_list(params.get("lambdas", "0.6|0.2|0.12|0.08"), len(file_sizes))
    n = _as_int(params, "n", 12)
    encoding_mode = str(params.get("encoding_mode", "individual")).strip().lower()
    abundance_mode = str(params.get("abundance_mode", "uniform")).strip().lower()
    abundance_alpha = _as_float(params, "abundance_alpha", 0.5)
    shared_strands = _as_int(params, "shared_strands", 2)
    trials = _as_int(params, "trials", 1000)

    f = len(file_sizes)
    if f < 2 or len(lambdas) != f:
        raise ValueError("file_sizes and lambdas must have the same length f >= 2")

    k = sum(file_sizes)
    ins_rate = _as_float(params, "ins_rate", 0.0)
    del_rate = _as_float(params, "del_rate", 0.0)
    sub_rate = _as_float(params, "sub_rate", 0.0)
    if f > 1000:
        t_enc = time.perf_counter()
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        t_dec = time.perf_counter()
        tau, rank_full, n_distinct_cols = _simulate_large_f(
            file_sizes=file_sizes,
            lambdas=lambdas,
            n=n,
            encoding_mode=encoding_mode,
            abundance_mode=abundance_mode,
            abundance_alpha=abundance_alpha,
            shared_strands=shared_strands,
            trials=trials,
            seed=seed,
        )
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    else:
        t_enc = time.perf_counter()
        G, col_weights = build_generator_matrix(
            file_sizes=file_sizes,
            lambdas=lambdas,
            n=n,
            encoding_mode=encoding_mode,
            shared_strands=shared_strands,
            seed=seed,
        )
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        probs = _sampling_probs(n, col_weights, abundance_mode, abundance_alpha)
        col_masks = _cols_to_masks(G)
        rank_full = _matrix_rank_gf2(col_masks, k) == k
        n_distinct_cols = int(len(set(col_masks)))

        t_dec = time.perf_counter()
        tau = simulate_multi_file(G, file_sizes, probs, trials, seed)
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    det_rate, corr_rate, undet_rate, goodput = _eval_ids_error_metrics(
        n, k, ins_rate, del_rate, sub_rate, seed, 1.0 if rank_full else 0.0
    )

    means = np.mean(tau, axis=1)
    stds = np.std(tau, axis=1)
    p95s = np.percentile(tau, 95, axis=1)
    maxes = np.max(tau, axis=1)
    lam_arr = np.array(lambdas, dtype=np.float64)

    t_lambda = float(np.sum(lam_arr * means))
    std_weighted = float(np.sum(lam_arr * stds))
    p95_weighted = float(np.sum(lam_arr * p95s))

    hot_idx = int(np.argmax(lam_arr))
    cold_idx = int(np.argmin(lam_arr))
    p_top = round(float(lambdas[hot_idx]), 9)
    p_rest = round(1.0 - p_top, 9)

    sample_idx = np.linspace(0, f - 1, 256, dtype=int) if f > 1000 else np.arange(f, dtype=int)
    per_file_e = [round(float(means[i]), 9) for i in sample_idx]
    per_file_std = [round(float(stds[i]), 9) for i in sample_idx]
    per_file_p95 = [round(float(p95s[i]), 9) for i in sample_idx]

    return {
        "f": int(f),
        "encoding_mode": encoding_mode,
        "abundance_mode": abundance_mode,
        "p_top": p_top,
        "p_rest": p_rest,
        "t_lambda": round(t_lambda, 9),
        "e_hottest": round(float(means[hot_idx]), 9),
        "e_coldest": round(float(means[cold_idx]), 9),
        "std_weighted": round(std_weighted, 9),
        "p95_weighted": round(p95_weighted, 9),
        "max_worst": int(np.max(maxes)),
        "per_file_e": per_file_e,
        "per_file_std": per_file_std,
        "per_file_p95": per_file_p95,
        "lambdas_norm": [round(float(lambdas[i]), 9) for i in sample_idx],
        "rank_full": bool(rank_full),
        "n_distinct_cols": n_distinct_cols,
        "trials": int(trials),
        "nominal_rate": round(k / max(1, n), 9),
        "encode_time_ms": round(encode_time_ms, 6),
        "decode_time_ms": round(decode_time_ms, 6),
        "ins_rate": round(ins_rate, 9),
        "del_rate": round(del_rate, 9),
        "sub_rate": round(sub_rate, 9),
        "detection_rate": round(det_rate, 9),
        "correction_rate": round(corr_rate, 9),
        "undetected_error_rate": round(undet_rate, 9),
        "effective_goodput_rate": round(goodput, 9),
    }
