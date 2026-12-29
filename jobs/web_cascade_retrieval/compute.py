"""
Volunteer-compute job for combinatorial web-cascade dependency retrieval.

Models a multi-depth asset DAG (e.g. index.html -> style.css, header, footer,
app.js -> sub-modules/images) where requesting a root page requires recovering
its entire transitive dependency closure.

Compares:
  - "individual":       disjoint per-file blocks, even parity
  - "demand_weighted":  disjoint blocks weighted by effective cascade demand
  - "together":         global mixed GF(2) XOR parity across all assets
  - "hybrid":           effective-demand parity + shared XOR parity strands
  - "cascade_bundled":  couples each root page with its shared dependencies

Conforms to docs/JOB_SPEC.md:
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
    n_sample = min(n_cols, 512)
    scale = n_cols / max(1, n_sample)
    for _ in range(trials):
        flips = rng.random((n_sample, block_len))
        is_ins = flips < ins_rate
        is_del = (flips >= ins_rate) & (flips < ins_rate + del_rate)
        is_sub = (flips >= ins_rate + del_rate) & (flips < ins_rate + del_rate + sub_rate)
        has_ins = np.any(is_ins, axis=1)
        has_del = np.any(is_del, axis=1)
        err_cnt = np.sum(is_ins | is_del | is_sub, axis=1)
        err_mask = err_cnt > 0
        n_err_strands = int(round(float(np.sum(err_mask)) * scale))
        det_trial = bool(np.any(has_ins | has_del | ((err_cnt & 1) == 1)))
        uncorr_trial = bool(np.any(err_cnt > 1))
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


def _page_demands(mode: str, n_pages: int) -> list[float]:
    s = str(mode).strip().lower()
    if s == "zipf":
        raw = [1.0 / (i + 1) for i in range(n_pages)]
    elif s == "uniform":
        raw = [1.0] * n_pages
    else:
        # tiered_5: top 20% pages are hot (weight 5), rest are cold (weight 1)
        n_hot = max(1, n_pages // 5)
        raw = [5.0 if i < n_hot else 1.0 for i in range(n_pages)]
    tot = sum(raw)
    return [x / tot for x in raw]


def _hamilton_apportion(total: int, weights: list[float]) -> list[int]:
    if total <= 0:
        return [0] * len(weights)
    s = sum(max(0.0, w) for w in weights)
    if s <= 0.0:
        weights = [1.0] * len(weights)
        s = float(len(weights))
    quotas = [total * max(0.0, w) / s for w in weights]
    alloc = [int(q) for q in quotas]
    rem = total - sum(alloc)
    order = sorted(range(len(weights)), key=lambda i: -(quotas[i] - alloc[i]))
    for idx in order[:rem]:
        alloc[idx] += 1
    return alloc


def _build_cascade_dag(
    n_pages: int,
    n_shared: int,
    depth: int,
    fanout: int,
    shared_asset_ratio: float,
    page_lambdas: list[float],
    seed: int,
) -> tuple[int, list[list[list[int]]], list[float]]:
    """
    Build a combinatorial dependency DAG:
      - Nodes 0 .. n_pages-1: root HTML pages
      - Nodes n_pages .. n_pages+n_shared-1: shared assets (CSS, header, footer, core JS)
      - Remaining nodes: page-specific/cold sub-assets created across levels 1 .. depth-1

    Returns:
      f: total number of files
      waves[p]: list of dependency levels [level_0, level_1, ..., level_{depth-1}] for page p
      eff_demand[u]: effective cascade demand weight for file u
    """
    rng = np.random.default_rng(seed + 1337)
    shared_start = n_pages
    next_cold_id = n_pages + n_shared

    waves: list[list[list[int]]] = []
    eff_demand: dict[int, float] = {}

    for p in range(n_pages):
        p_waves: list[list[int]] = [[p]]
        seen = {p}
        frontier = [p]
        for _d in range(1, depth):
            nxt: list[int] = []
            for _node in frontier:
                for _c in range(fanout):
                    if n_shared > 0 and rng.random() < shared_asset_ratio:
                        child = shared_start + int(rng.integers(0, n_shared))
                    else:
                        child = next_cold_id
                        next_cold_id += 1
                    if child not in seen:
                        seen.add(child)
                        nxt.append(child)
            p_waves.append(nxt)
            frontier = nxt
        waves.append(p_waves)
        lam_p = page_lambdas[p]
        for u in seen:
            eff_demand[u] = eff_demand.get(u, 0.0) + lam_p

    f = next_cold_id
    eff_list = [eff_demand.get(u, 1e-6) for u in range(f)]
    return f, waves, eff_list


def _cols_to_masks(G: np.ndarray) -> list[int]:
    k, n = G.shape
    masks = []
    for j in range(n):
        m = 0
        for r in range(k):
            if G[r, j]:
                m |= 1 << r
        masks.append(m)
    return masks


def _matrix_rank_gf2(col_masks: list[int]) -> int:
    basis: dict[int, int] = {}
    for m in col_masks:
        x = m
        while x:
            lsb = x & -x
            if lsb in basis:
                x ^= basis[lsb]
            else:
                basis[lsb] = x
                break
    return len(basis)


def _block_parity_cols(k: int, start: int, size: int, n_extra: int, rng: np.random.Generator) -> list[np.ndarray]:
    cols: list[np.ndarray] = []
    for p in range(n_extra):
        v = np.zeros(k, dtype=np.int8)
        if p == 0:
            v[start : start + size] = 1
        elif size == 1:
            v[start] = 1
        else:
            bits = rng.integers(0, 2, size=size, dtype=np.int8)
            if not np.any(bits):
                bits[p % size] = 1
            v[start : start + size] = bits
        cols.append(v)
    return cols


def _build_G(
    file_sizes: list[int],
    eff_demand: list[float],
    waves: list[list[list[int]]],
    n: int,
    encoding_mode: str,
    shared_strands: int,
    seed: int,
) -> np.ndarray:
    f = len(file_sizes)
    k = sum(file_sizes)
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")

    ranges: list[tuple[int, int]] = []
    pos = 0
    for s in file_sizes:
        ranges.append((pos, pos + s))
        pos += s

    cols: list[np.ndarray] = []
    for r in range(k):
        v = np.zeros(k, dtype=np.int8)
        v[r] = 1
        cols.append(v)

    extra = n - k
    rng = np.random.default_rng(seed + 9001)

    if encoding_mode == "individual":
        alloc = _hamilton_apportion(extra, [1.0] * f)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
    elif encoding_mode == "demand_weighted":
        alloc = _hamilton_apportion(extra, eff_demand)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
    elif encoding_mode == "together":
        for _ in range(extra):
            v = rng.integers(0, 2, size=k, dtype=np.int8)
            if not np.any(v):
                v[0] = 1
            cols.append(v)
    elif encoding_mode == "hybrid":
        n_sh = min(extra, max(0, shared_strands))
        alloc = _hamilton_apportion(extra - n_sh, eff_demand)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
        for _ in range(n_sh):
            v = rng.integers(0, 2, size=k, dtype=np.int8)
            if not np.any(v):
                v[0] = 1
            cols.append(v)
    elif encoding_mode == "cascade_bundled":
        n_sh = min(extra, max(0, shared_strands))
        alloc = _hamilton_apportion(extra - n_sh, eff_demand)
        for fi, (s, e) in enumerate(ranges):
            cols.extend(_block_parity_cols(k, s, e - s, alloc[fi], rng))
        n_pages = len(waves)
        for idx_s in range(n_sh):
            p = idx_s % n_pages
            v = np.zeros(k, dtype=np.int8)
            for lvl in waves[p][:2]:
                for u in lvl:
                    s, e = ranges[u]
                    v[s:e] = 1
            if not np.any(v):
                v[0] = 1
            cols.append(v)
    else:
        raise ValueError(f"Unsupported encoding_mode: {encoding_mode!r}")

    return np.column_stack(cols)


def _simulate_exact_gf2(G: np.ndarray, file_sizes: list[int], trials: int, seed: int) -> np.ndarray:
    k, n = G.shape
    f = len(file_sizes)
    col_masks = _cols_to_masks(G)
    file_masks = []
    pos = 0
    for s in file_sizes:
        file_masks.append(((1 << s) - 1) << pos)
        pos += s

    rng = np.random.default_rng(seed)
    tau = np.empty((f, trials), dtype=np.int64)
    all_k_mask = (1 << k) - 1

    for t in range(trials):
        seen_idx_mask = 0
        null_basis = [1 << r for r in range(k)]
        done = set()
        steps = 0
        while len(done) < f:
            j = int(rng.integers(0, n))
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
                    if fi not in done and (rec & file_masks[fi]) == file_masks[fi]:
                        tau[fi, t] = steps
                        done.add(fi)
    return tau


def _simulate_large_f(
    file_sizes: list[int],
    eff_demand: list[float],
    n: int,
    encoding_mode: str,
    shared_strands: int,
    trials: int,
    seed: int,
) -> np.ndarray:
    f = len(file_sizes)
    k = sum(file_sizes)
    extra = n - k
    use_shared = encoding_mode in ("together", "hybrid", "cascade_bundled")
    n_sh = min(extra, max(0, shared_strands)) if use_shared else 0
    weights = [1.0] * f if encoding_mode in ("individual", "together") else eff_demand
    alloc = _hamilton_apportion(extra - n_sh, weights)
    block_lens = np.array([file_sizes[i] + alloc[i] for i in range(f)], dtype=np.int64)
    need = np.array(file_sizes, dtype=np.int64)
    strand_to_file = np.repeat(np.arange(f, dtype=np.int64), block_lens)
    if n_sh > 0:
        strand_to_file = np.concatenate([strand_to_file, np.full(n_sh, f, dtype=np.int64)])

    probs = np.full(n, 1.0 / n, dtype=np.float64)
    inv_probs = np.full(n, float(n), dtype=np.float64)
    block_start = np.zeros(f, dtype=np.int64)
    if f > 1:
        block_start[1:] = np.cumsum(block_lens[:-1])

    rng = np.random.default_rng(seed)
    tau = np.empty((f, trials), dtype=np.int64)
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

        if n_sh > 0:
            shared_ranks = np.nonzero(~file_mask)[0]
            if len(shared_ranks) > 0:
                shared_draws = draw_at_rank[shared_ranks]
                slow_order = np.argsort(tau_t)[::-1]
                k_cover = min(len(shared_draws), f)
                tau_t[slow_order[:k_cover]] = np.minimum(
                    tau_t[slow_order[:k_cover]], shared_draws[:k_cover]
                )
        tau[:, t] = tau_t
    return tau


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 701)
    n_pages = _as_int(params, "n_pages", 10)
    n_shared = _as_int(params, "n_shared", 4)
    depth = _as_int(params, "depth", 3)
    fanout = _as_int(params, "fanout", 2)
    shared_asset_ratio = _as_float(params, "shared_asset_ratio", 0.5)
    demand_mode = str(params.get("demand_mode", "tiered_5")).strip().lower()
    size_mode = str(params.get("size_mode", "equal:1")).strip().lower()
    encoding_mode = str(params.get("encoding_mode", "individual")).strip().lower()
    redundancy_factor = _as_float(params, "redundancy_factor", 1.5)
    shared_strands = _as_int(params, "shared_strands", 8)
    trials = _as_int(params, "trials", 20)
    ins_rate = _as_float(params, "ins_rate", 0.0)
    del_rate = _as_float(params, "del_rate", 0.0)
    sub_rate = _as_float(params, "sub_rate", 0.0)

    page_lambdas = _page_demands(demand_mode, n_pages)
    f, waves, eff_demand = _build_cascade_dag(
        n_pages=n_pages,
        n_shared=n_shared,
        depth=depth,
        fanout=fanout,
        shared_asset_ratio=shared_asset_ratio,
        page_lambdas=page_lambdas,
        seed=seed,
    )

    if size_mode.startswith("asymmetric:"):
        parts = size_mode.split(":")
        hot_sz, cold_sz = int(parts[1]), int(parts[2])
        med = float(np.median(eff_demand))
        file_sizes = [hot_sz if d >= med else cold_sz for d in eff_demand]
    else:
        sz = int(size_mode.split(":", 1)[1]) if ":" in size_mode else 1
        file_sizes = [sz] * f

    k = sum(file_sizes)
    n = max(k, int(round(k * redundancy_factor)))

    if f > 800:
        t_enc = time.perf_counter()
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        rank_full = True
        t_dec = time.perf_counter()
        tau = _simulate_large_f(file_sizes, eff_demand, n, encoding_mode, shared_strands, trials, seed)
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0
    else:
        t_enc = time.perf_counter()
        G = _build_G(file_sizes, eff_demand, waves, n, encoding_mode, shared_strands, seed)
        encode_time_ms = (time.perf_counter() - t_enc) * 1000.0
        rank_full = _matrix_rank_gf2(_cols_to_masks(G)) == k
        t_dec = time.perf_counter()
        tau = _simulate_exact_gf2(G, file_sizes, trials, seed)
        decode_time_ms = (time.perf_counter() - t_dec) * 1000.0

    det_rate, corr_rate, undet_rate, goodput = _eval_ids_error_metrics(
        n, k, ins_rate, del_rate, sub_rate, seed, 1.0 if rank_full else 0.0
    )

    # Compute per-page buffered closure latency & unbuffered sequential wavefront latency
    page_buf = np.empty((n_pages, trials), dtype=np.float64)
    page_wave = np.empty((n_pages, trials), dtype=np.float64)
    cascade_sizes = []
    for p in range(n_pages):
        all_nodes = [u for lvl in waves[p] for u in lvl]
        cascade_sizes.append(len(all_nodes))
        page_buf[p] = np.max(tau[all_nodes], axis=0)
        wave_sum = np.zeros(trials, dtype=np.float64)
        for lvl in waves[p]:
            if lvl:
                wave_sum += np.max(tau[lvl], axis=0)
        page_wave[p] = wave_sum

    lam_arr = np.array(page_lambdas, dtype=np.float64)
    means_buf = np.mean(page_buf, axis=1)
    means_wave = np.mean(page_wave, axis=1)
    stds_buf = np.std(page_buf, axis=1)
    p95s_buf = np.percentile(page_buf, 95, axis=1)

    hot_idx = int(np.argmax(lam_arr))
    cold_idx = int(np.argmin(lam_arr))

    return {
        "f": int(f),
        "n_pages": int(n_pages),
        "depth": int(depth),
        "fanout": int(fanout),
        "encoding_mode": encoding_mode,
        "mean_cascade_size": round(float(np.mean(cascade_sizes)), 6),
        "t_lambda": round(float(np.sum(lam_arr * means_buf)), 9),
        "t_lambda_wavefront": round(float(np.sum(lam_arr * means_wave)), 9),
        "e_hottest_cascade": round(float(means_buf[hot_idx]), 9),
        "e_coldest_cascade": round(float(means_buf[cold_idx]), 9),
        "std_weighted": round(float(np.sum(lam_arr * stds_buf)), 9),
        "p95_weighted": round(float(np.sum(lam_arr * p95s_buf)), 9),
        "rank_full": bool(rank_full),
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
