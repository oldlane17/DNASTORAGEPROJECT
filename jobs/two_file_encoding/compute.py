"""
Volunteer-compute job for two-file hot/cold DNA storage encoding experiments.

Compares three encoding modes over GF(2):
  - "individual": file-dedicated blocks (disjoint columns for hot and cold files)
  - "together":   joint encoding with systematic columns + mixed hot/cold XOR columns
  - "hybrid":     dedicated hot and cold blocks plus `shared_strands` mixed XOR columns

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
mathematical core mirrored in dna_storage/coupon_collector.py, Ch. 8 Sec. 8.4):
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O
  - Deterministic given params["seed"]
  - Returns flat JSON-serializable dict matching job.json output_schema
"""

import numpy as np


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _cols_to_masks(G: np.ndarray) -> list[int]:
    """Pack each column of binary matrix G (shape k x n) into a Python int bitmask."""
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
    """
    Return a bitmask of coordinates r in [0, k-1] such that e_r lies in col_span(S) over GF(2).

    Uses RREF on the augmented matrix [M | I_k] where row r of M records which
    sampled columns contain a 1 in coordinate r. A coordinate e_r is recoverable
    iff (R * e_r)_i == 0 for every zero row i of RREF(M).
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


def _matrix_rank_gf2(col_masks: list[int], k: int) -> int:
    """Compute the rank over GF(2) of a set of column bitmasks."""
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


def _block_parity_cols(
    k: int,
    start: int,
    size: int,
    n_extra: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_extra` non-zero GF(2) parity columns supported on [start, start + size)."""
    cols = []
    if n_extra <= 0 or size <= 0:
        return cols
    seen: set[tuple[int, ...]] = set()
    # First add an all-ones parity column (MDS-like for single erasure in the block)
    if size >= 2:
        c = np.zeros(k, dtype=np.int8)
        c[start : start + size] = 1
        cols.append(c)
        seen.add(tuple(int(v) for v in c[start : start + size]))
    max_unique_parity = max(0, (1 << size) - 1 - size)
    while len(cols) < n_extra:
        vec = rng.integers(0, 2, size=size, dtype=np.int8)
        if int(vec.sum()) < 2 and size >= 2:
            i1, i2 = rng.choice(size, size=2, replace=False)
            vec[i1] = 1
            vec[i2] = 1
        if int(vec.sum()) == 0:
            vec[0] = 1
        key = tuple(int(v) for v in vec)
        if len(seen) < max_unique_parity and key in seen:
            continue
        seen.add(key)
        c = np.zeros(k, dtype=np.int8)
        c[start : start + size] = vec
        cols.append(c)
    return cols


def _mixed_parity_cols(
    k: int,
    s_hot: int,
    s_cold: int,
    n_mixed: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate `n_mixed` GF(2) columns with non-zero support in BOTH hot and cold blocks."""
    cols = []
    if n_mixed <= 0:
        return cols
    seen: set[tuple[int, ...]] = set()
    # Include the full all-ones column first when creating mixed parity
    c_all = np.ones(k, dtype=np.int8)
    cols.append(c_all)
    seen.add(tuple(int(v) for v in c_all))
    max_unique_mixed = ((1 << s_hot) - 1) * ((1 << s_cold) - 1)
    while len(cols) < n_mixed:
        c = np.zeros(k, dtype=np.int8)
        hot_vec = rng.integers(0, 2, size=s_hot, dtype=np.int8)
        if int(hot_vec.sum()) == 0:
            hot_vec[rng.integers(0, s_hot)] = 1
        cold_vec = rng.integers(0, 2, size=s_cold, dtype=np.int8)
        if int(cold_vec.sum()) == 0:
            cold_vec[rng.integers(0, s_cold)] = 1
        c[:s_hot] = hot_vec
        c[s_hot : s_hot + s_cold] = cold_vec
        key = tuple(int(v) for v in c)
        if len(seen) < max_unique_mixed and key in seen:
            continue
        seen.add(key)
        cols.append(c)
    return cols


def build_generator_matrix(
    s_hot: int,
    s_cold: int,
    n: int,
    encoding_mode: str,
    n_hot: int,
    shared_strands: int,
    seed: int,
) -> np.ndarray:
    """
    Construct a k x n generator matrix G over GF(2) for the chosen encoding mode.
    Rows 0..s_hot-1 correspond to the hot file; rows s_hot..k-1 to the cold file.
    """
    k = s_hot + s_cold
    if n < k:
        raise ValueError(f"n ({n}) must be >= s_hot + s_cold ({k})")

    rng = np.random.default_rng(seed + 1000003)
    cols: list[np.ndarray] = []

    # Systematic identity columns ensure full rank k for every mode
    for i in range(k):
        e = np.zeros(k, dtype=np.int8)
        e[i] = 1
        cols.append(e)

    extra = n - k

    if encoding_mode == "individual":
        if n_hot < 0:
            extra_hot = extra // 2
        else:
            clamped_hot = max(s_hot, min(n - s_cold, n_hot))
            extra_hot = clamped_hot - s_hot
        extra_cold = extra - extra_hot
        cols.extend(_block_parity_cols(k, 0, s_hot, extra_hot, rng))
        cols.extend(_block_parity_cols(k, s_hot, s_cold, extra_cold, rng))

    elif encoding_mode == "together":
        cols.extend(_mixed_parity_cols(k, s_hot, s_cold, extra, rng))

    elif encoding_mode == "hybrid":
        if shared_strands < 0:
            n_mixed = extra // 2
        else:
            n_mixed = max(0, min(extra, shared_strands))
        rem = extra - n_mixed
        if n_hot < 0:
            extra_hot = (rem + 1) // 2
        else:
            clamped_hot = max(s_hot, min(s_hot + rem, n_hot))
            extra_hot = clamped_hot - s_hot
        extra_cold = rem - extra_hot
        cols.extend(_block_parity_cols(k, 0, s_hot, extra_hot, rng))
        cols.extend(_block_parity_cols(k, s_hot, s_cold, extra_cold, rng))
        cols.extend(_mixed_parity_cols(k, s_hot, s_cold, n_mixed, rng))

    else:
        raise ValueError(
            f"Unsupported encoding_mode: {encoding_mode!r}. "
            "Expected one of 'individual', 'together', 'hybrid'."
        )

    return np.column_stack(cols)


def simulate_recovery(
    G: np.ndarray,
    s_hot: int,
    s_cold: int,
    trials: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Monte Carlo simulation of uniform sampling with replacement from columns of G.
    Returns (tau_hot, tau_cold) arrays of length `trials`.
    """
    k, n = G.shape
    col_masks = _cols_to_masks(G)
    hot_mask = (1 << s_hot) - 1
    cold_mask = ((1 << s_cold) - 1) << s_hot

    # Cache recoverable coordinate bitmasks keyed by the subset bitmask of sampled column indices
    span_cache: dict[int, int] = {0: 0}

    rng = np.random.default_rng(seed)
    tau_hot = np.empty(trials, dtype=np.int64)
    tau_cold = np.empty(trials, dtype=np.int64)

    for t in range(trials):
        seen_idx_mask = 0
        seen_cols: list[int] = []
        rec_mask = 0
        hot_done = False
        cold_done = False
        steps = 0

        while not (hot_done and cold_done):
            j = int(rng.integers(0, n))
            steps += 1
            bit = 1 << j
            if not (seen_idx_mask & bit):
                seen_idx_mask |= bit
                seen_cols.append(col_masks[j])
                cached = span_cache.get(seen_idx_mask)
                if cached is None:
                    cached = _recoverable_coords_mask(seen_cols, k)
                    span_cache[seen_idx_mask] = cached
                rec_mask = cached

                if not hot_done and (rec_mask & hot_mask) == hot_mask:
                    tau_hot[t] = steps
                    hot_done = True
                if not cold_done and (rec_mask & cold_mask) == cold_mask:
                    tau_cold[t] = steps
                    cold_done = True

    return tau_hot, tau_cold


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 42)
    s_hot = _as_int(params, "s_hot", 3)
    s_cold = _as_int(params, "s_cold", 3)
    n = _as_int(params, "n", 10)
    p_hot = _as_float(params, "p_hot", 0.7)
    encoding_mode = str(params.get("encoding_mode", "individual")).strip().lower()
    n_hot = _as_int(params, "n_hot", -1)
    shared_strands = _as_int(params, "shared_strands", 0)
    trials = _as_int(params, "trials", 1000)

    if s_hot < 1 or s_cold < 1:
        raise ValueError("s_hot and s_cold must be >= 1")
    if not (0.0 <= p_hot <= 1.0):
        raise ValueError("p_hot must be in [0, 1]")
    if trials < 1:
        raise ValueError("trials must be >= 1")

    k = s_hot + s_cold
    p_cold = 1.0 - p_hot

    G = build_generator_matrix(
        s_hot=s_hot,
        s_cold=s_cold,
        n=n,
        encoding_mode=encoding_mode,
        n_hot=n_hot,
        shared_strands=shared_strands,
        seed=seed,
    )

    col_masks = _cols_to_masks(G)
    hot_mask = (1 << s_hot) - 1
    cold_mask = ((1 << s_cold) - 1) << s_hot

    n_hot_cols = sum(1 for cm in col_masks if (cm & hot_mask) and not (cm & cold_mask))
    n_cold_cols = sum(1 for cm in col_masks if (cm & cold_mask) and not (cm & hot_mask))
    n_shared_cols = sum(1 for cm in col_masks if (cm & hot_mask) and (cm & cold_mask))
    rank_full = _matrix_rank_gf2(col_masks, k) == k
    n_distinct_cols = len(set(col_masks))

    tau_hot, tau_cold = simulate_recovery(
        G=G,
        s_hot=s_hot,
        s_cold=s_cold,
        trials=trials,
        seed=seed,
    )

    e_hot = float(np.mean(tau_hot))
    e_cold = float(np.mean(tau_cold))
    t_lambda = p_hot * e_hot + p_cold * e_cold

    std_hot = float(np.std(tau_hot))
    std_cold = float(np.std(tau_cold))
    std_weighted = p_hot * std_hot + p_cold * std_cold

    p95_hot = float(np.percentile(tau_hot, 95))
    p95_cold = float(np.percentile(tau_cold, 95))

    p_hot_r = round(p_hot, 9)
    p_cold_r = round(1.0 - p_hot_r, 9)

    return {
        "encoding_mode": encoding_mode,
        "p_hot": p_hot_r,
        "p_cold": p_cold_r,
        "e_hot": round(e_hot, 9),
        "e_cold": round(e_cold, 9),
        "t_lambda": round(t_lambda, 9),
        "std_hot": round(std_hot, 9),
        "std_cold": round(std_cold, 9),
        "std_weighted": round(std_weighted, 9),
        "p95_hot": round(p95_hot, 9),
        "p95_cold": round(p95_cold, 9),
        "max_hot": int(np.max(tau_hot)),
        "max_cold": int(np.max(tau_cold)),
        "rank_full": bool(rank_full),
        "n_distinct_cols": int(n_distinct_cols),
        "n_hot_cols": int(n_hot_cols),
        "n_cold_cols": int(n_cold_cols),
        "n_shared_cols": int(n_shared_cols),
        "trials": int(trials),
    }
