"""
Volunteer-compute job: sitemap_cache_hit

Extends the two-stage sitemap.xml registry experiment with a local entry cache:
  - The first `cache_size` entries in the sitemap order are eligible to be cached.
  - When a file is cached, the registry lookup stage (tau_reg = 0) is skipped with
    probability `cache_hit_prob` (modeling cache hits vs occasional invalidations).

Variants:
  - "baseline_unordered":       cold files at top, uniform encoding
  - "ordered_uniform_encoding": hot files at top, uniform encoding
  - "ordered_hot_encoding":     hot files at top, hot-encoded registry + data pool

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
mathematical core mirrored in dna_storage/coupon_collector.py, Ch. 8 Sec. 8.4-8.5):
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O
  - Deterministic given params["seed"]
"""

import numpy as np


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).replace(";", "|").split("|") if x.strip()]


def _parse_float_list(raw: str) -> list[float]:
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
    f = len(chunk_of_file)
    k = n_chunks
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
            alloc = _hamilton_apportion(reg_extra, [max(w, 1e-6) for w in chunk_demands])
            for ch in range(n_chunks):
                for _ in range(alloc[ch]):
                    v = np.zeros(k, dtype=np.int8)
                    v[ch] = 1
                    if ch > 0:
                        v[ch - 1] = 1
                    cols.append(v)
                    col_weights.append(max(chunk_demands[ch], 1e-6))
        else:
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
    span_cache: dict[int, int] = {0: 0}
    rng = np.random.default_rng(seed + 200003)
    tau_reg = np.empty((f, trials), dtype=np.int64)
    all_done = (1 << f) - 1

    for t in range(trials):
        seen_idx_mask = 0
        seen_cols: list[int] = []
        done = 0
        steps = 0
        while done != all_done:
            j = int(np.searchsorted(cdf, rng.random(), side="right"))
            if j >= reg_n:
                j = reg_n - 1
            steps += 1
            bit = 1 << j
            if not (seen_idx_mask & bit):
                seen_idx_mask |= bit
                seen_cols.append(col_masks[j])
                rec = span_cache.get(seen_idx_mask)
                if rec is None:
                    rec = _recoverable_coords_mask(seen_cols, k)
                    span_cache[seen_idx_mask] = rec
                for fi in range(f):
                    fbit = 1 << fi
                    if not (done & fbit):
                        pm = prefix_masks[chunk_of_file[fi]]
                        if (rec & pm) == pm:
                            tau_reg[fi, t] = steps
                            done |= fbit
    return tau_reg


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
    span_cache: dict[int, int] = {0: 0}
    rng = np.random.default_rng(seed + 300007)
    tau_data = np.empty((f, trials), dtype=np.int64)
    all_done = (1 << f) - 1

    for t in range(trials):
        seen_idx_mask = 0
        seen_cols: list[int] = []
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
                seen_cols.append(col_masks[j])
                rec = span_cache.get(seen_idx_mask)
                if rec is None:
                    rec = _recoverable_coords_mask(seen_cols, k)
                    span_cache[seen_idx_mask] = rec
                for fi in range(f):
                    fbit = 1 << fi
                    if not (done & fbit) and (rec & file_masks[fi]) == file_masks[fi]:
                        tau_data[fi, t] = steps
                        done |= fbit
    return tau_data


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 601)
    file_sizes = _parse_int_list(params.get("file_sizes", "2|2|2|2"))
    lambdas = _parse_float_list(params.get("lambdas", "0.65|0.20|0.10|0.05"))
    variant = str(params.get("variant", "ordered_uniform_encoding")).strip().lower()
    entries_per_chunk = max(1, _as_int(params, "entries_per_chunk", 1))
    reg_extra = max(0, _as_int(params, "reg_extra", 2))
    data_n = _as_int(params, "data_n", 12)
    abundance_alpha = _as_float(params, "abundance_alpha", 0.5)
    cache_size = max(0, _as_int(params, "cache_size", 1))
    cache_hit_prob = _as_float(params, "cache_hit_prob", 0.9)
    trials = _as_int(params, "trials", 1500)

    if not (0.0 <= cache_hit_prob <= 1.0):
        raise ValueError("cache_hit_prob must be in [0, 1]")

    f = len(file_sizes)
    n_chunks = int(np.ceil(f / entries_per_chunk))

    if variant == "baseline_unordered":
        order = sorted(range(f), key=lambda i: lambdas[i])
        hot_encoded = False
    elif variant == "ordered_uniform_encoding":
        order = sorted(range(f), key=lambda i: lambdas[i], reverse=True)
        hot_encoded = False
    elif variant == "ordered_hot_encoding":
        order = sorted(range(f), key=lambda i: lambdas[i], reverse=True)
        hot_encoded = True
    else:
        raise ValueError(f"Unsupported variant: {variant!r}")

    chunk_of_file = [0] * f
    for rank, fi in enumerate(order):
        chunk_of_file[fi] = rank // entries_per_chunk

    cached_files = set(order[: min(cache_size, f)])

    tau_reg_raw = _simulate_prefix_sitemap(
        n_chunks=n_chunks,
        reg_extra=reg_extra,
        chunk_of_file=chunk_of_file,
        hot_encoded=hot_encoded,
        lambdas=lambdas,
        trials=trials,
        seed=seed,
    )
    G_data, data_probs = _build_data_pool(
        file_sizes=file_sizes,
        lambdas=lambdas,
        data_n=data_n,
        hot_encoded=hot_encoded,
        abundance_alpha=abundance_alpha,
        seed=seed,
    )
    tau_data = _simulate_data_pool(G_data, file_sizes, data_probs, trials, seed)

    # Apply cache hit mask per trial for entries present in the local cache
    rng_cache = np.random.default_rng(seed + 400009)
    tau_reg = tau_reg_raw.copy()
    cache_hits = np.zeros(f, dtype=np.float64)
    for fi in range(f):
        if fi in cached_files and cache_hit_prob > 0.0:
            hits = rng_cache.random(trials) < cache_hit_prob
            tau_reg[fi, hits] = 0
            cache_hits[fi] = float(np.mean(hits))

    tau_total = tau_reg + tau_data

    per_file_e_reg = [round(float(np.mean(tau_reg[i])), 9) for i in range(f)]
    per_file_e_data = [round(float(np.mean(tau_data[i])), 9) for i in range(f)]
    per_file_e_total = [round(float(np.mean(tau_total[i])), 9) for i in range(f)]

    reg_weighted = sum(lambdas[i] * float(np.mean(tau_reg[i])) for i in range(f))
    data_weighted = sum(lambdas[i] * float(np.mean(tau_data[i])) for i in range(f))
    t_lambda = sum(lambdas[i] * float(np.mean(tau_total[i])) for i in range(f))
    std_weighted = sum(lambdas[i] * float(np.std(tau_total[i])) for i in range(f))
    p95_weighted = sum(lambdas[i] * float(np.percentile(tau_total[i], 95)) for i in range(f))
    effective_cache_hit_rate = sum(lambdas[i] * float(cache_hits[i]) for i in range(f))

    hot_idx = int(np.argmax(lambdas))
    cold_idx = int(np.argmin(lambdas))

    return {
        "f": int(f),
        "variant": variant,
        "hot_encoded": bool(hot_encoded),
        "cache_size": int(cache_size),
        "cache_hit_prob": round(cache_hit_prob, 9),
        "effective_cache_hit_rate": round(effective_cache_hit_rate, 9),
        "reg_weighted": round(reg_weighted, 9),
        "data_weighted": round(data_weighted, 9),
        "t_lambda": round(t_lambda, 9),
        "e_hottest": per_file_e_total[hot_idx],
        "e_coldest": per_file_e_total[cold_idx],
        "std_weighted": round(std_weighted, 9),
        "p95_weighted": round(p95_weighted, 9),
        "per_file_e_reg": per_file_e_reg,
        "per_file_e_data": per_file_e_data,
        "per_file_e_total": per_file_e_total,
        "trials": int(trials),
    }
