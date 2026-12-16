"""
Volunteer-compute job: indel_channel_stability

Tests stability and recovery performance of individual, demand_weighted,
together, and hybrid GF(2) encodings under two physical DNA channel faults:
  1. `dropout_rate` (delta in [0, 1)): probability that a sampled read is corrupted
     by uncorrectable indel/sequencing errors and produces a wasted draw.
  2. `permanent_loss` (integer >= 0): number of encoded strands permanently lost
     from the pool before retrieval begins.

Always checks recoverability of the surviving pool first, so unrecoverable
loss events are recorded accurately in success rates instead of looping forever.

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
mathematical core mirrored in dna_storage/coupon_collector.py, Ch. 8 Sec. 8.5.2):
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


def _hamilton_apportion(total: int, weights: list[float]) -> list[int]:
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


def _mixed_parity_cols(k: int, ranges: list[tuple[int, int]], n_mixed: int, rng: np.random.Generator) -> list[np.ndarray]:
    cols = []
    if n_mixed <= 0 or len(ranges) < 2:
        return cols
    seen: set[tuple[int, ...]] = set()
    c_all = np.ones(k, dtype=np.int8)
    cols.append(c_all)
    seen.add(tuple(int(v) for v in c_all))
    max_unique = 1
    for s, e in ranges:
        max_unique *= (1 << (e - s)) - 1
    while len(cols) < n_mixed:
        c = np.zeros(k, dtype=np.int8)
        for s, e in ranges:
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


def _build_G(
    file_sizes: list[int],
    lambdas: list[float],
    n: int,
    encoding_mode: str,
    shared_strands: int,
    seed: int,
) -> np.ndarray:
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= sum(file_sizes) ({k})")
    ranges = []
    pos = 0
    for s in file_sizes:
        ranges.append((pos, pos + s))
        pos += s

    rng = np.random.default_rng(seed + 1000003)
    cols: list[np.ndarray] = []
    for i in range(k):
        v = np.zeros(k, dtype=np.int8)
        v[i] = 1
        cols.append(v)

    extra = n - k
    if encoding_mode == "individual":
        alloc = _hamilton_apportion(extra, [1.0] * f)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
    elif encoding_mode == "demand_weighted":
        alloc = _hamilton_apportion(extra, lambdas)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
    elif encoding_mode == "together":
        cols.extend(_mixed_parity_cols(k, ranges, extra, rng))
    elif encoding_mode == "hybrid":
        n_mixed = max(0, min(extra, shared_strands if shared_strands >= 0 else extra // 2))
        rem = extra - n_mixed
        alloc = _hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
        cols.extend(_mixed_parity_cols(k, ranges, n_mixed, rng))
    elif encoding_mode == "systematic_repeat_hot":
        alloc = _hamilton_apportion(extra, lambdas)
        for fi, (s, e) in enumerate(ranges):
            sz = e - s
            for p_idx in range(alloc[fi]):
                v = np.zeros(k, dtype=np.int8)
                v[s + (p_idx % sz)] = 1
                cols.append(v)
    elif encoding_mode == "pairwise_hot_cold":
        vbl_cap = max(0, (k - 2) // 2)
        n_mixed = min(extra, vbl_cap, max(1, extra // 2))
        rem = extra - n_mixed
        alloc = _hamilton_apportion(rem, lambdas)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
        hot_files = [i for i, lam in enumerate(lambdas) if lam > 1.0 / f] or [0]
        cold_files = [i for i in range(f) if i not in hot_files] or [f - 1]
        for p_idx in range(n_mixed):
            hs, he = ranges[hot_files[p_idx % len(hot_files)]]
            cs, ce = ranges[cold_files[p_idx % len(cold_files)]]
            v = np.zeros(k, dtype=np.int8)
            v[hs + (p_idx % (he - hs))] = 1
            v[cs + (p_idx % (ce - cs))] = 1
            cols.append(v)
    elif encoding_mode == "cold_heavy_parity":
        inv_w = [1.0 / max(lam, 1e-6) for lam in lambdas]
        alloc = _hamilton_apportion(extra, inv_w)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
    else:
        raise ValueError(f"Unsupported encoding_mode: {encoding_mode!r}")

    return np.column_stack(cols)


def _simulate_large_f(
    file_sizes: list[int],
    lambdas: list[float],
    n: int,
    encoding_mode: str,
    shared_strands: int,
    dropout_rate: float,
    permanent_loss: int,
    trials: int,
    seed: int,
) -> tuple[list[int], list[int], int, int, int, int]:
    """Fast vectorized simulator for OS-scale f > 1000 under dropout and permanent loss."""
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= sum(file_sizes) ({k})")
    extra = n - k
    use_shared = encoding_mode in ("together", "hybrid", "systematic_repeat_hot")
    n_shared = min(extra, max(0, shared_strands)) if use_shared else 0
    ded_extra = extra - n_shared

    if encoding_mode in ("individual", "together"):
        weights = [1.0] * f
    elif encoding_mode == "cold_heavy_parity":
        weights = [1.0 / max(lam, 1e-6) for lam in lambdas]
    else:
        weights = list(lambdas)

    alloc = _hamilton_apportion(ded_extra, weights)
    block_lens = np.array([file_sizes[i] + alloc[i] for i in range(f)], dtype=np.int64)
    strand_to_file = np.repeat(np.arange(f, dtype=np.int64), block_lens)
    if n_shared > 0:
        strand_to_file = np.concatenate([strand_to_file, np.full(n_shared, f, dtype=np.int64)])

    hot_idx = int(np.argmax(lambdas))
    cold_idx = int(np.argmin(lambdas))
    rng = np.random.default_rng(seed)

    hot_times: list[int] = []
    cold_times: list[int] = []
    hot_ok = 0
    cold_ok = 0
    both_ok = 0
    wasted_total = 0

    for _ in range(trials):
        if permanent_loss > 0:
            lost = rng.choice(n, size=permanent_loss, replace=False)
            surv_mask = np.ones(n, dtype=bool)
            surv_mask[lost] = False
            surv_files = strand_to_file[surv_mask]
        else:
            surv_files = strand_to_file

        m_surv = len(surv_files)
        hot_pos = np.nonzero(surv_files == hot_idx)[0]
        cold_pos = np.nonzero(surv_files == cold_idx)[0]
        shared_pos = np.nonzero(surv_files == f)[0]

        can_hot = len(hot_pos) >= file_sizes[hot_idx] or (
            n_shared > 0 and len(hot_pos) + len(shared_pos) >= file_sizes[hot_idx]
        )
        can_cold = len(cold_pos) >= file_sizes[cold_idx] or (
            n_shared > 0 and len(cold_pos) + len(shared_pos) >= file_sizes[cold_idx]
        )
        if can_hot:
            hot_ok += 1
        if can_cold:
            cold_ok += 1
        if can_hot and can_cold:
            both_ok += 1
        if not (can_hot and can_cold):
            continue

        probs = np.full(m_surv, 1.0 / m_surv, dtype=np.float64)
        t_exp = rng.exponential(float(m_surv), size=m_surv)
        order = np.argsort(t_exp, kind="mergesort")
        p_ord = probs[order]
        p_rem = np.clip(np.cumsum(p_ord[::-1])[::-1], 1e-12, 1.0)
        inter = rng.geometric(p_rem)
        if dropout_rate > 0.0:
            dropped = rng.negative_binomial(inter, 1.0 - dropout_rate)
            inter_tot = inter + dropped
            cum_wasted = np.cumsum(dropped, dtype=np.int64)
        else:
            inter_tot = inter
            cum_wasted = np.zeros(m_surv, dtype=np.int64)
        draw_at_rank = np.cumsum(inter_tot, dtype=np.int64)

        arr = surv_files[order]
        hot_ranks = np.nonzero(arr == hot_idx)[0]
        cold_ranks = np.nonzero(arr == cold_idx)[0]
        shared_ranks = np.nonzero(arr == f)[0]

        r_hot = hot_ranks[file_sizes[hot_idx] - 1] if len(hot_ranks) >= file_sizes[hot_idx] else shared_ranks[file_sizes[hot_idx] - len(hot_ranks) - 1]
        r_cold = cold_ranks[file_sizes[cold_idx] - 1] if len(cold_ranks) >= file_sizes[cold_idx] else shared_ranks[file_sizes[cold_idx] - len(cold_ranks) - 1]

        hot_times.append(int(draw_at_rank[r_hot]))
        cold_times.append(int(draw_at_rank[r_cold]))
        r_both = max(int(r_hot), int(r_cold))
        wasted_total += int(cum_wasted[r_both])

    return hot_times, cold_times, hot_ok, cold_ok, both_ok, wasted_total


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 501)
    f_hint = _as_int(params, "f", 0)
    file_sizes = _parse_int_list(params.get("file_sizes", "3|3"), f_hint)
    lambdas = _parse_float_list(params.get("lambdas", "0.75|0.25"), len(file_sizes))
    n = _as_int(params, "n", 10)
    encoding_mode = str(params.get("encoding_mode", "individual")).strip().lower()
    shared_strands = _as_int(params, "shared_strands", 2)
    dropout_rate = _as_float(params, "dropout_rate", 0.1)
    permanent_loss = max(0, _as_int(params, "permanent_loss", 1))
    trials = _as_int(params, "trials", 1500)

    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError("dropout_rate must be in [0, 1)")
    if permanent_loss >= n:
        raise ValueError("permanent_loss must be < n")


    f = len(file_sizes)
    k = sum(file_sizes)
    ins_rate = _as_float(params, "ins_rate", 0.0)
    del_rate = _as_float(params, "del_rate", 0.0)
    sub_rate = _as_float(params, "sub_rate", 0.0)
    hot_idx = int(np.argmax(lambdas))
    cold_idx = int(np.argmin(lambdas))
    if f > 1000:
        t_enc = time.perf_counter()
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        t_dec = time.perf_counter()
        hot_times, cold_times, hot_ok, cold_ok, both_ok, wasted_total = _simulate_large_f(
            file_sizes,
            lambdas,
            n,
            encoding_mode,
            shared_strands,
            dropout_rate,
            permanent_loss,
            trials,
            seed,
        )
    else:
        t_enc = time.perf_counter()
        G = _build_G(file_sizes, lambdas, n, encoding_mode, shared_strands, seed)
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        col_masks = _cols_to_masks(G)

        file_masks = []
        pos = 0
        for s in file_sizes:
            file_masks.append(((1 << s) - 1) << pos)
            pos += s

        span_cache: dict[int, int] = {0: 0}
        t_dec = time.perf_counter()
        rng = np.random.default_rng(seed)

        hot_times = []
        cold_times = []
        both_ok = 0
        hot_ok = 0
        cold_ok = 0
        wasted_total = 0

        for _ in range(trials):
            if permanent_loss > 0:
                lost = set(int(x) for x in rng.choice(n, size=permanent_loss, replace=False))
                surviving = [j for j in range(n) if j not in lost]
            else:
                surviving = list(range(n))

            surv_key = 0
            for j in surviving:
                surv_key |= 1 << j
            surv_rec = span_cache.get(surv_key)
            if surv_rec is None:
                surv_rec = _recoverable_coords_mask([col_masks[j] for j in surviving], k)
                span_cache[surv_key] = surv_rec

            can_hot = (surv_rec & file_masks[hot_idx]) == file_masks[hot_idx]
            can_cold = (surv_rec & file_masks[cold_idx]) == file_masks[cold_idx]
            if can_hot:
                hot_ok += 1
            if can_cold:
                cold_ok += 1
            if can_hot and can_cold:
                both_ok += 1

            if not (can_hot or can_cold):
                continue

            seen_idx_mask = 0
            null_basis = [1 << r for r in range(k)]
            all_k_mask = (1 << k) - 1
            done_hot = not can_hot
            done_cold = not can_cold
            steps = 0
            n_surv = len(surviving)

            while not (done_hot and done_cold):
                steps += 1
                if rng.random() < dropout_rate:
                    wasted_total += 1
                    continue
                j = surviving[int(rng.integers(0, n_surv))]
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
                    rec = (~forbidden) & all_k_mask
                    if not done_hot and (rec & file_masks[hot_idx]) == file_masks[hot_idx]:
                        hot_times.append(steps)
                        done_hot = True
                    if not done_cold and (rec & file_masks[cold_idx]) == file_masks[cold_idx]:
                        cold_times.append(steps)
                        done_cold = True

    e_hot = float(np.mean(hot_times)) if hot_times else 0.0
    e_cold = float(np.mean(cold_times)) if cold_times else 0.0
    std_hot = float(np.std(hot_times)) if hot_times else 0.0
    std_cold = float(np.std(cold_times)) if cold_times else 0.0
    p95_hot = float(np.percentile(hot_times, 95)) if hot_times else 0.0
    p95_cold = float(np.percentile(cold_times, 95)) if cold_times else 0.0

    p_hot = lambdas[hot_idx]
    p_cold = lambdas[cold_idx]
    t_lambda = p_hot * e_hot + p_cold * e_cold
    std_weighted = p_hot * std_hot + p_cold * std_cold
    p95_weighted = p_hot * p95_hot + p_cold * p95_cold

    hot_success = hot_ok / trials
    cold_success = cold_ok / trials
    both_success = both_ok / trials
    decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    det_rate, corr_rate, undet_rate, goodput = _eval_ids_error_metrics(
        n, k, ins_rate, del_rate, sub_rate, seed, both_success
    )

    return {
        "encoding_mode": encoding_mode,
        "dropout_rate": round(dropout_rate, 9),
        "permanent_loss": int(permanent_loss),
        "e_hot_cond": round(e_hot, 9),
        "e_cold_cond": round(e_cold, 9),
        "t_lambda_cond": round(t_lambda, 9),
        "std_weighted_cond": round(std_weighted, 9),
        "p95_weighted_cond": round(p95_weighted, 9),
        "hot_success_rate": round(hot_success, 9),
        "cold_success_rate": round(cold_success, 9),
        "both_success_rate": round(both_success, 9),
        "wasted_draws_mean": round(wasted_total / trials, 9),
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
