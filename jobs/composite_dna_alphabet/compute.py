"""
Volunteer-compute job: composite_dna_alphabet

Models composite (degenerate / multi-component) DNA storage using standard
IUPAC mixture letters representing 1-, 2-, 3-, and 4-component base mixtures:
  - 1-component: A, C, G, T (pure bases, 100%)
  - 2-component: M (A/C), R (A/G), W (A/T), S (C/G), Y (C/T), K (G/T) (50% each)
  - 3-component: V (A/C/G), H (A/C/T), D (A/G/T), B (C/G/T) (~33.3% each)
  - 4-component: N (A/C/G/T) (25% each)

For each composite symbol, sequencing draws `read_depth` reads from a
multinomial distribution perturbed by substitution noise `sub_rate`, then
decodes via exact maximum-likelihood (log-probability matching) over the
active alphabet.

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
models composite DNA letters from Ch. 1 Sec. 1.1.2 / Anavy et al. [AVA+19]):
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O
  - Deterministic given params["seed"]
"""

import math
import time
import numpy as np

# Standard IUPAC composite alphabet mapped to (A, C, G, T) composition tuples
IUPAC_COMPOSITION = {
    # 1-component (pure)
    "A": (1.0, 0.0, 0.0, 0.0),
    "C": (0.0, 1.0, 0.0, 0.0),
    "G": (0.0, 0.0, 1.0, 0.0),
    "T": (0.0, 0.0, 0.0, 1.0),
    # 2-component (50% / 50%)
    "M": (0.5, 0.5, 0.0, 0.0),
    "R": (0.5, 0.0, 0.5, 0.0),
    "W": (0.5, 0.0, 0.0, 0.5),
    "S": (0.0, 0.5, 0.5, 0.0),
    "Y": (0.0, 0.5, 0.0, 0.5),
    "K": (0.0, 0.0, 0.5, 0.5),
    # 3-component (~33.3% each)
    "V": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0),
    "H": (1.0 / 3.0, 1.0 / 3.0, 0.0, 1.0 / 3.0),
    "D": (1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0),
    "B": (0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    # 4-component (25% each)
    "N": (0.25, 0.25, 0.25, 0.25),
}

ALPHABETS = {
    "base4": ["A", "C", "G", "T"],
    "power2_8": ["A", "C", "G", "T", "M", "R", "W", "S"],
    "iupac_10": ["A", "C", "G", "T", "M", "R", "W", "S", "Y", "K"],
    "iupac_14": ["A", "C", "G", "T", "M", "R", "W", "S", "Y", "K", "V", "H", "D", "B"],
    "iupac_15": ["A", "C", "G", "T", "M", "R", "W", "S", "Y", "K", "V", "H", "D", "B", "N"],
}


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _noisy_probs(base_probs: np.ndarray, sub_rate: float) -> np.ndarray:
    """Apply symmetric base substitution error rate `sub_rate` to composition matrix (M, 4)."""
    if sub_rate <= 0.0:
        return base_probs
    return (1.0 - sub_rate) * base_probs + (sub_rate / 3.0) * (1.0 - base_probs)


def _component_count(symbol: str) -> int:
    return sum(1 for v in IUPAC_COMPOSITION[symbol] if v > 0.0)


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 801)
    alphabet_mode = str(params.get("alphabet_mode", "iupac_15")).strip().lower()
    read_depth = _as_int(params, "read_depth", 20)
    sub_rate = _as_float(params, "sub_rate", 0.02)
    n_symbols = _as_int(params, "n_symbols", 4000)

    if alphabet_mode not in ALPHABETS:
        raise ValueError(
            f"Unsupported alphabet_mode: {alphabet_mode!r}. "
            f"Expected one of {sorted(ALPHABETS.keys())}."
        )
    if read_depth < 1:
        raise ValueError("read_depth must be >= 1")
    if not (0.0 <= sub_rate < 0.75):
        raise ValueError("sub_rate must be in [0, 0.75)")
    if n_symbols < 1:
        raise ValueError("n_symbols must be >= 1")

    symbols = ALPHABETS[alphabet_mode]
    m = len(symbols)
    comp_counts = np.array([_component_count(s) for s in symbols], dtype=np.int64)

    t_enc = time.perf_counter()
    P_clean = np.array([IUPAC_COMPOSITION[s] for s in symbols], dtype=np.float64)  # (M, 4)
    P_obs = _noisy_probs(P_clean, sub_rate)
    # Smooth slightly for safe log-likelihood scoring when sub_rate == 0
    eps = 1e-12
    log_P = np.log(np.clip(P_obs, eps, 1.0))  # (M, 4)

    rng = np.random.default_rng(seed)
    true_idx = rng.integers(0, m, size=n_symbols)
    encode_time_ms = (time.perf_counter() - t_enc) * 1000.0

    # Vectorized multinomial sequencing simulation grouped by true symbol index
    t_dec = time.perf_counter()
    pred_idx = np.empty(n_symbols, dtype=np.int64)
    for s_idx in range(m):
        mask = true_idx == s_idx
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        reads = rng.multinomial(read_depth, P_obs[s_idx], size=cnt)  # (cnt, 4)
        # Maximum-likelihood decoding: argmax_j sum_b reads[b] * log P_obs[j, b]
        ll = reads @ log_P.T  # (cnt, M)
        pred_idx[mask] = np.argmax(ll, axis=1)
    decode_time_ms = (time.perf_counter() - t_dec) * 1000.0

    correct = pred_idx == true_idx
    accuracy = float(np.mean(correct))
    ser = 1.0 - accuracy

    # Per-component accuracy (1, 2, 3, 4 components; -1.0 if component not in alphabet)
    true_comp = comp_counts[true_idx]
    comp_acc = {}
    for c in (1, 2, 3, 4):
        cmask = true_comp == c
        if int(cmask.sum()) > 0:
            comp_acc[c] = round(float(np.mean(correct[cmask])), 9)
        else:
            comp_acc[c] = -1.0

    bits_per_cycle = math.log2(m)
    logical_density_gain = bits_per_cycle / 2.0
    effective_bits_per_cycle = bits_per_cycle * accuracy
    cycles_for_1024_bits = int(math.ceil(1024.0 / bits_per_cycle))

    accuracy_r = round(accuracy, 9)
    ser_r = round(1.0 - accuracy_r, 9)

    return {
        "alphabet_mode": alphabet_mode,
        "alphabet_size": int(m),
        "alphabet_letters": "".join(symbols),
        "read_depth": int(read_depth),
        "sub_rate": round(sub_rate, 9),
        "bits_per_cycle": round(bits_per_cycle, 9),
        "logical_density_gain": round(logical_density_gain, 9),
        "symbol_accuracy": accuracy_r,
        "symbol_error_rate": ser_r,
        "effective_bits_per_cycle": round(effective_bits_per_cycle, 9),
        "cycles_for_1024_bits": int(cycles_for_1024_bits),
        "acc_1comp": comp_acc[1],
        "acc_2comp": comp_acc[2],
        "acc_3comp": comp_acc[3],
        "acc_4comp": comp_acc[4],
        "n_symbols": int(n_symbols),
        "nominal_rate": 1.0,
        "encode_time_ms": round(encode_time_ms, 6),
        "decode_time_ms": round(decode_time_ms, 6),
        "ins_rate": 0.0,
        "del_rate": 0.0,
        "detection_rate": 0.0,
        "correction_rate": accuracy_r,
        "undetected_error_rate": ser_r,
        "effective_goodput_rate": accuracy_r,
    }
