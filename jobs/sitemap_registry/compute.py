"""
Volunteer-compute job for the two-stage sitemap.xml registry retrieval experiment.

Each file i has:
  - size file_sizes[i]
  - individual demand probability lambdas[i] (some VERY hot, some room-temperature/cold)

Retrieval proceeds in two stages:
  1. Registry stage (sitemap.xml):
     The sitemap is divided into ordered chunks of `entries_per_chunk` file entries.
     To locate file i's pointer, you must recover the sitemap prefix chunks 0 .. chunk(i)
     (uniformly sampled with replacement from the encoded sitemap pool of `reg_n` strands).
     Hot files placed higher in sitemap.xml sit in earlier chunks, reducing expected lookup draws.
  2. Data stage:
     Once file i is located, recover file i's payload symbols from the data pool of `data_n` strands.

Variants (`variant`):
  - "baseline_unordered":
      Random/fixed order in sitemap.xml AND uniform data encoding.
      Isolates the worst-case baseline with neither sitemap ordering nor hot encoding.
  - "ordered_uniform_encoding":
      Hot files placed HIGHER in sitemap.xml (sorted by descending lambda_i),
      but ALL files are encoded identically (uniform parity & uniform strand abundance).
  - "ordered_hot_encoding":
      Hot files placed HIGHER in sitemap.xml AND given hot encoding
      (demand-weighted parity strands + optional demand-weighted strand abundance).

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


def _build_data_pool(
    file_sizes: list[int],
    lambdas: list[float],
    data_n: int,
    hot_encoded: bool,
    abundance_alpha: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    k = sum(file_sizes)
    if data_n < k:
        raise ValueError(f"data_n ({data_n}) must be >= sum(file_sizes) ({k})")
    rng = np.random.default_rng(seed + 100003)
    cols: list[np.ndarray] = []
    col_weights: list[float] = []
    pos = 0
    ranges = []
    for fi, s in enumerate(file_sizes):
        ranges.append((pos, pos + s))
        for r in range(pos, pos + s):
            v = np.zeros(k, dtype=np.int8)
            v[r] = 1
            cols.append(v)
            col_weights.append(lambdas[fi])
        pos += s

    extra = data_n - k
    alloc = _hamilton_apportion(extra, lambdas if hot_encoded else [1.0] * len(file_sizes))
    for fi, (s, e) in enumerate(ranges):
        pcols = _block_parity_cols(k, s, e - s, alloc[fi], rng)
        cols.extend(pcols)
        col_weights.extend([lambdas[fi]] * len(pcols))

    if hot_encoded and abundance_alpha > 0.0:
        raw = np.array([max(w, 1e-6) ** abundance_alpha for w in col_weights], dtype=np.float64)
        probs = raw / raw.sum()
    else:
        probs = np.full(data_n, 1.0 / data_n, dtype=np.float64)

    return np.column_stack(cols), probs


def _simulate_prefix_sitemap(
    n_chunks: int,
    reg_extra: int,
    chunk_of_file: list[int],
    hot_encoded: bool,
    lambdas: list[float],
    trials: int,
    seed: int,
) -> np.ndarray:
    """
    Simulate recovering sitemap prefix 0..chunk(i) for each file i.
    Each chunk has 1 systematic strand; `reg_extra` parity strands protect either
    all chunks evenly or earlier (hot) chunks more heavily when `hot_encoded=True`.
    """
    f = len(chunk_of_file)
    k = n_chunks
    rng = np.random.default_rng(seed + 200003)

    # Build chunk-level demand weights for sitemap parity allocation
    chunk_demands = [0.0] * n_chunks
    for fi, ch in enumerate(chunk_of_file):
        chunk_demands[ch] += lambdas[fi]

    cols: list[np.ndarray] = []
    col_weights: list[float] = []
    for ch in range(n_chunks):
        v = np.zeros(k, dtype=np.int8)
        v[ch] = 1
        cols.append(v)
        col_weights.append(max(chunk_demands[ch], 1e-6))

    if reg_extra > 0:
        if hot_encoded:
            # Protect hotter (earlier) chunks with dedicated/small-prefix parities
            alloc = _hamilton_apportion(reg_extra, [max(w, 1e-6) for w in chunk_demands])
            for ch in range(n_chunks):
                for _ in range(alloc[ch]):
                    v = np.zeros(k, dtype=np.int8)
                    v[ch] = 1
                    # Also couple with the immediately preceding chunk when ch > 0
                    if ch > 0:
                        v[ch - 1] = 1
                    cols.append(v)
                    col_weights.append(max(chunk_demands[ch], 1e-6))
        else:
            # Uniform sitemap parity: cyclic pairs / all-ones parity
            for p in range(reg_extra):
                v = np.zeros(k, dtype=np.int8)
                v[p % n_chunks] = 1
                v[(p + 1) % n_chunks] = 1
                if n_chunks == 1:
                    v[0] = 1
                cols.append(v)
                col_weights.append(1.0)

    G_reg = np.column_stack(cols)
    reg_n = G_reg.shape[1]
    col_masks = _cols_to_masks(G_reg)

    if hot_encoded:
        raw = np.array([max(w, 1e-6) ** 0.5 for w in col_weights], dtype=np.float64)
        probs = raw / raw.sum()
    else:
        probs = np.full(reg_n, 1.0 / reg_n, dtype=np.float64)

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    prefix_masks = [(1 << (ch + 1)) - 1 for ch in range(n_chunks)]
    chunk_tau = np.empty((n_chunks, trials), dtype=np.int64)
    all_chunks_done = (1 << n_chunks) - 1
    all_k_mask = (1 << k) - 1

    for t in range(trials):
        seen_idx_mask = 0
        null_basis = [1 << r for r in range(k)]
        done_chunks = 0
        steps = 0
        while done_chunks != all_chunks_done:
            j = int(np.searchsorted(cdf, rng.random(), side="right"))
            if j >= reg_n:
                j = reg_n - 1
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
                if pivot_idx != -1:
                    v0 = null_basis.pop(pivot_idx)
                    for idx_v in range(len(null_basis)):
                        v = null_basis[idx_v]
                        if (v & cm).bit_count() & 1:
                            null_basis[idx_v] = v ^ v0
                    forbidden = 0
                    for v in null_basis:
                        forbidden |= v
                    rec = (~forbidden) & all_k_mask
                    for ch in range(n_chunks):
                        cbit = 1 << ch
                        if not (done_chunks & cbit) and (rec & prefix_masks[ch]) == prefix_masks[ch]:
                            chunk_tau[ch, t] = steps
                            done_chunks |= cbit
    return chunk_tau[np.array(chunk_of_file, dtype=np.int64)]


def _simulate_data_pool_large_f(
    file_sizes: list[int],
    lambdas: list[float],
    data_n: int,
    hot_encoded: bool,
    abundance_alpha: float,
    trials: int,
    seed: int,
) -> np.ndarray:
    """Fast vectorized exact-order-statistic data pool simulator for OS-scale f > 1000."""
    f = len(file_sizes)
    k = sum(file_sizes)
    if data_n < k:
        raise ValueError(f"data_n ({data_n}) must be >= sum(file_sizes) ({k})")
    extra = data_n - k
    alloc = _hamilton_apportion(extra, lambdas if hot_encoded else [1.0] * f)
    block_lens = np.array([file_sizes[i] + alloc[i] for i in range(f)], dtype=np.int64)
    need = np.array(file_sizes, dtype=np.int64)
    strand_to_file = np.repeat(np.arange(f, dtype=np.int64), block_lens)

    if hot_encoded and abundance_alpha > 0.0:
        f_w = np.array([max(l, 1e-6) ** abundance_alpha for l in lambdas], dtype=np.float64)
        s_w = np.repeat(f_w, block_lens)
        probs = s_w / s_w.sum()
    else:
        probs = np.full(data_n, 1.0 / data_n, dtype=np.float64)

    block_start = np.zeros(f, dtype=np.int64)
    if f > 1:
        block_start[1:] = np.cumsum(block_lens[:-1])

    rng = np.random.default_rng(seed + 300007)
    tau_data = np.empty((f, trials), dtype=np.int64)
    inv_probs = 1.0 / probs
    for t in range(trials):
        t_exp = rng.exponential(inv_probs)
        order = np.argsort(t_exp, kind="mergesort")
        p_ord = probs[order]
        p_rem = np.clip(np.cumsum(p_ord[::-1])[::-1], 1e-12, 1.0)
        inter = rng.geometric(p_rem)
        draw_at_rank = np.cumsum(inter, dtype=np.int64)

        arr_files = strand_to_file[order]
        idx_by_file = np.argsort(arr_files, kind="stable")
        target_ranks = idx_by_file[block_start + need - 1]
        tau_data[:, t] = draw_at_rank[target_ranks]
    return tau_data


def _simulate_data_pool(
    G: np.ndarray,
    file_sizes: list[int],
    probs: np.ndarray,
    trials: int,
    seed: int,
) -> np.ndarray:
    k, n = G.shape
    f = len(file_sizes)
    col_masks = _cols_to_masks(G)
    file_masks = []
    pos = 0
    for s in file_sizes:
        file_masks.append(((1 << s) - 1) << pos)
        pos += s

    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed + 300007)
    tau_data = np.empty((f, trials), dtype=np.int64)
    all_done = (1 << f) - 1
    all_k_mask = (1 << k) - 1

    for t in range(trials):
        seen_idx_mask = 0
        null_basis = [1 << r for r in range(k)]
        done = 0
        steps = 0
        while done != all_done:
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
                rec = (~forbidden) & all_k_mask
                for fi in range(f):
                    fbit = 1 << fi
                    if not (done & fbit) and (rec & file_masks[fi]) == file_masks[fi]:
                        tau_data[fi, t] = steps
                        done |= fbit
    return tau_data


def run(params: dict) -> dict:
    """Single entry point required by docs/JOB_SPEC.md (self-contained for worker.py execution;
mathematical core mirrored in dna_storage/coupon_collector.py, Ch. 8 Sec. 8.4-8.5)."""
    seed = _as_int(params, "seed", 301)
    f_hint = _as_int(params, "f", 0)
    file_sizes = _parse_int_list(params.get("file_sizes", "2|2|2|2"), f_hint)
    lambdas = _parse_float_list(params.get("lambdas", "0.65|0.20|0.10|0.05"), len(file_sizes))
    variant = str(params.get("variant", "ordered_uniform_encoding")).strip().lower()
    entries_per_chunk = max(1, _as_int(params, "entries_per_chunk", 1))
    reg_extra = max(0, _as_int(params, "reg_extra", 2))
    data_n = _as_int(params, "data_n", 12)
    abundance_alpha = _as_float(params, "abundance_alpha", 0.5)
    trials = _as_int(params, "trials", 1500)

    f = len(file_sizes)
    if f < 2 or len(lambdas) != f:
        raise ValueError("file_sizes and lambdas must have the same length f >= 2")

    n_chunks = int(np.ceil(f / entries_per_chunk))

    if variant == "baseline_unordered":
        # Coldest files accidentally at top (worst-case ordering), uniform encoding
        order = sorted(range(f), key=lambda i: lambdas[i])
        hot_encoded = False
    elif variant == "ordered_uniform_encoding":
        # Hot files placed higher in sitemap.xml; all files encoded identically
        order = sorted(range(f), key=lambda i: lambdas[i], reverse=True)
        hot_encoded = False
    elif variant == "ordered_hot_encoding":
        # Hot files placed higher in sitemap.xml AND hot-encoded (data + sitemap)
        order = sorted(range(f), key=lambda i: lambdas[i], reverse=True)
        hot_encoded = True
    else:
        raise ValueError(f"Unsupported variant: {variant!r}")

    chunk_of_file = [0] * f
    for rank, fi in enumerate(order):
        chunk_of_file[fi] = rank // entries_per_chunk

    ins_rate = _as_float(params, "ins_rate", 0.0)
    del_rate = _as_float(params, "del_rate", 0.0)
    sub_rate = _as_float(params, "sub_rate", 0.0)
    k_total = sum(file_sizes)

    if f > 1000:
        t_enc = time.perf_counter()
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        t_dec = time.perf_counter()
        tau_reg = _simulate_prefix_sitemap(
            n_chunks=n_chunks,
            reg_extra=reg_extra,
            chunk_of_file=chunk_of_file,
            hot_encoded=hot_encoded,
            lambdas=lambdas,
            trials=trials,
            seed=seed,
        )
        tau_data = _simulate_data_pool_large_f(
            file_sizes=file_sizes,
            lambdas=lambdas,
            data_n=data_n,
            hot_encoded=hot_encoded,
            abundance_alpha=abundance_alpha,
            trials=trials,
            seed=seed,
        )
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    else:
        t_enc = time.perf_counter()
        G_data, data_probs = _build_data_pool(
            file_sizes=file_sizes,
            lambdas=lambdas,
            data_n=data_n,
            hot_encoded=hot_encoded,
            abundance_alpha=abundance_alpha,
            seed=seed,
        )
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0

        t_dec = time.perf_counter()
        tau_reg = _simulate_prefix_sitemap(
            n_chunks=n_chunks,
            reg_extra=reg_extra,
            chunk_of_file=chunk_of_file,
            hot_encoded=hot_encoded,
            lambdas=lambdas,
            trials=trials,
            seed=seed,
        )
        tau_data = _simulate_data_pool(G_data, file_sizes, data_probs, trials, seed)
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    det_rate, corr_rate, undet_rate, goodput = _eval_ids_error_metrics(
        data_n, k_total, ins_rate, del_rate, sub_rate, seed, 1.0
    )
    tau_total = tau_reg + tau_data

    means_reg = np.mean(tau_reg, axis=1)
    means_data = np.mean(tau_data, axis=1)
    means_total = np.mean(tau_total, axis=1)
    stds_total = np.std(tau_total, axis=1)
    p95s_total = np.percentile(tau_total, 95, axis=1)
    lam_arr = np.array(lambdas, dtype=np.float64)

    reg_weighted = float(np.sum(lam_arr * means_reg))
    data_weighted = float(np.sum(lam_arr * means_data))
    t_lambda = float(np.sum(lam_arr * means_total))
    std_weighted = float(np.sum(lam_arr * stds_total))
    p95_weighted = float(np.sum(lam_arr * p95s_total))

    hot_idx = int(np.argmax(lam_arr))
    cold_idx = int(np.argmin(lam_arr))

    sample_idx = np.linspace(0, f - 1, 256, dtype=int) if f > 1000 else np.arange(f, dtype=int)
    per_file_e_reg = [round(float(means_reg[i]), 9) for i in sample_idx]
    per_file_e_data = [round(float(means_data[i]), 9) for i in sample_idx]
    per_file_e_total = [round(float(means_total[i]), 9) for i in sample_idx]
    per_file_std_total = [round(float(stds_total[i]), 9) for i in sample_idx]

    return {
        "f": int(f),
        "variant": variant,
        "hot_encoded": bool(hot_encoded),
        "reg_weighted": round(reg_weighted, 9),
        "data_weighted": round(data_weighted, 9),
        "t_lambda": round(t_lambda, 9),
        "e_hottest": round(float(means_total[hot_idx]), 9),
        "e_coldest": round(float(means_total[cold_idx]), 9),
        "std_weighted": round(std_weighted, 9),
        "p95_weighted": round(p95_weighted, 9),
        "per_file_e_reg": per_file_e_reg,
        "per_file_e_data": per_file_e_data,
        "per_file_e_total": per_file_e_total,
        "per_file_std_total": per_file_std_total,
        "sitemap_order": [int(order[i]) for i in sample_idx],
        "trials": int(trials),
        "nominal_rate": round(k_total / max(1, data_n), 9),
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
