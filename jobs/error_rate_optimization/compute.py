"""
Volunteer-compute job: error_rate_optimization

Evaluates error detection, error correction / reconstruction, and effective code rate
(defined as information bits / actual sent bits) under arbitrary insertion, deletion,
and substitution error rates with a fixed deterministic seed.

Modes (`experiment_mode`):
  - "uncoded":          raw blocks (or repetition/majority when n_reads > 1)
  - "vt_inner":         Varshamov-Tenengolts VT_0(n) single-indel code (Ch. 5)
  - "hamming_inner":    [7, 4, 3] Hamming single-substitution code (App. A.2 / Ch. 7)
  - "outer_gf2":        systematic GF(2) outer erasure/parity code across blocks (Ch. 6 & 8)
  - "vt_plus_outer":    concatenated VT_0 inner code + GF(2) outer erasure code (Ch. 5 + 6)

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution).
"""

from __future__ import annotations

import time

import numpy as np


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


# ---------------------------------------------------------------------------
# Channel: Insertion + Deletion + Substitution with fixed RNG
# ---------------------------------------------------------------------------

def _apply_ids_channel(
    bits: list[int],
    ins_rate: float,
    del_rate: float,
    sub_rate: float,
    rng: np.random.Generator,
) -> list[int]:
    """
    Apply symbol-level deletions, substitutions, and insertions deterministically.
    Each transmitted bit is independently deleted (prob del_rate), or else flipped
    (prob sub_rate), and an insertion occurs before/after with prob ins_rate.
    """
    out: list[int] = []
    for b in bits:
        if ins_rate > 0.0 and rng.random() < ins_rate:
            out.append(int(rng.integers(0, 2)))
        if del_rate > 0.0 and rng.random() < del_rate:
            continue
        if sub_rate > 0.0 and rng.random() < sub_rate:
            out.append(b ^ 1)
        else:
            out.append(b)
    if ins_rate > 0.0 and rng.random() < ins_rate:
        out.append(int(rng.integers(0, 2)))
    return out


def _edit_distance(a: list[int], b: list[int]) -> int:
    m, n = len(a), len(b)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


# ---------------------------------------------------------------------------
# Varshamov-Tenengolts VT_0(n) encoder/decoder (Ch. 5)
# ---------------------------------------------------------------------------

def _vt_syndrome(bits: list[int]) -> int:
    return sum((i + 1) * b for i, b in enumerate(bits))


def _vt_encode_systematic_approx(info_bits: list[int]) -> list[int]:
    """
    Encode `len(info_bits)` bits into VT_0(n) using Levenshtein-style
    power-of-two parity positions (1, 2, 4, 8, ...) so n = k + ceil(log2(k+1)) + 1.
    """
    k = len(info_bits)
    # Find smallest n such that n - ceil(log2(n+1)) >= k (reserve power-of-two positions + 1)
    r = 1
    while (1 << r) - r - 1 < k:
        r += 1
    n = k + r
    pow2 = {1 << i for i in range(r)}  # 1-indexed parity positions
    cw = [0] * n
    it = iter(info_bits)
    for idx1 in range(1, n + 1):
        if idx1 not in pow2:
            cw[idx1 - 1] = next(it)
    # Set power-of-2 positions so sum_{i=1}^n i * cw[i-1] == 0 (mod n + 1)
    rem = (-_vt_syndrome(cw)) % (n + 1)
    for bit_idx in range(r - 1, -1, -1):
        pos = 1 << bit_idx
        if rem >= pos:
            cw[pos - 1] = 1
            rem -= pos
    return cw


def _vt_extract_info(cw: list[int], k: int) -> list[int]:
    n = len(cw)
    r = n - k
    pow2 = {1 << i for i in range(r)}
    return [cw[idx1 - 1] for idx1 in range(1, n + 1) if idx1 not in pow2][:k]


def _vt_detect_and_decode(y: list[int], n_orig: int) -> tuple[bool, list[int] | None]:
    """
    Detect errors and attempt single-deletion / single-insertion VT_0(n_orig) decoding.
    Returns (error_detected, decoded_codeword_or_None).
    """
    ly = len(y)
    if ly == n_orig:
        if _vt_syndrome(y) % (n_orig + 1) == 0:
            return False, y
        return True, None  # Detected syndrome error (e.g. substitution), cannot correct
    if ly == n_orig - 1:
        w = sum(y)
        delta = (-_vt_syndrome(y)) % (n_orig + 1)
        if delta <= w:
            ones_right = 0
            ins_pos = ly
            for pos in range(ly, -1, -1):
                if ones_right == delta:
                    ins_pos = pos
                    break
                if pos > 0 and y[pos - 1] == 1:
                    ones_right += 1
            return True, y[:ins_pos] + [0] + y[ins_pos:]
        zeros_needed = delta - w - 1
        zeros_left = 0
        ins_pos = 0
        for pos in range(ly + 1):
            if zeros_left == zeros_needed:
                ins_pos = pos
                break
            if pos < ly and y[pos] == 0:
                zeros_left += 1
        return True, y[:ins_pos] + [1] + y[ins_pos:]
    if ly == n_orig + 1:
        w = sum(y)
        delta = _vt_syndrome(y) % (n_orig + 1)
        if delta == 0:
            return True, y[:-1]
        if delta == w:
            return True, y[1:]
        if delta < w:
            ones_right = 0
            for pos in range(ly - 1, -1, -1):
                if y[pos] == 0 and ones_right == delta:
                    return True, y[:pos] + y[pos + 1 :]
                if y[pos] == 1:
                    ones_right += 1
        else:
            zeros_needed = delta - w
            zeros_left = 0
            for pos, ch in enumerate(y):
                if ch == 1 and zeros_left == zeros_needed:
                    return True, y[:pos] + y[pos + 1 :]
                if ch == 0:
                    zeros_left += 1
        return True, None
    return True, None


# ---------------------------------------------------------------------------
# [7, 4, 3] Hamming Code (App. A.2 / Ch. 7)
# ---------------------------------------------------------------------------

_HAMMING_G = np.array(
    [
        [1, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 1],
    ],
    dtype=np.int8,
)
_HAMMING_H = np.array(
    [
        [0, 1, 1, 1, 1, 0, 0],
        [1, 0, 1, 1, 0, 1, 0],
        [1, 1, 0, 1, 0, 0, 1],
    ],
    dtype=np.int8,
)
_HAMMING_SYN_MAP = {tuple(int(v) for v in _HAMMING_H[:, c]): c for c in range(7)}


def _hamming_encode_4(bits4: list[int]) -> list[int]:
    v = np.array(bits4, dtype=np.int8)
    return [int(x) for x in (v @ _HAMMING_G) % 2]


def _hamming_detect_and_decode(y: list[int]) -> tuple[bool, list[int] | None]:
    if len(y) != 7:
        return True, None
    vec = np.array(y, dtype=np.int8)
    syn = tuple(int(v) for v in (_HAMMING_H @ vec) % 2)
    if syn == (0, 0, 0):
        return False, y[:4]
    col = _HAMMING_SYN_MAP.get(syn)
    if col is None:
        return True, None
    fixed = y.copy()
    fixed[col] ^= 1
    return True, fixed[:4]


# ---------------------------------------------------------------------------
# GF(2) Systematic Outer Code across strands (Ch. 6 & 8)
# ---------------------------------------------------------------------------

def _build_outer_gf2_matrix(k_blocks: int, n_blocks: int, rng: np.random.Generator) -> np.ndarray:
    cols = []
    for i in range(k_blocks):
        e = np.zeros(k_blocks, dtype=np.int8)
        e[i] = 1
        cols.append(e)
    extra = n_blocks - k_blocks
    for p in range(extra):
        if p == 0 and k_blocks >= 2:
            v = np.ones(k_blocks, dtype=np.int8)
        else:
            v = rng.integers(0, 2, size=k_blocks, dtype=np.int8)
            if int(v.sum()) == 0:
                v[0] = 1
        cols.append(v)
    return np.column_stack(cols)


def _solve_gf2(A: np.ndarray, B: np.ndarray) -> np.ndarray | None:
    """Solve A X = B over GF(2) where A is (m, k) and B is (m, width). Returns X (k, width) or None."""
    m, k = A.shape
    w = B.shape[1]
    aug = np.concatenate([A.copy(), B.copy()], axis=1) & 1
    piv_row = 0
    piv_cols: list[int] = []
    for col in range(k):
        if piv_row >= m:
            break
        found = -1
        for r in range(piv_row, m):
            if aug[r, col]:
                found = r
                break
        if found == -1:
            continue
        if found != piv_row:
            aug[[piv_row, found]] = aug[[found, piv_row]]
        for r in range(m):
            if r != piv_row and aug[r, col]:
                aug[r] ^= aug[piv_row]
        piv_cols.append(col)
        piv_row += 1
    if len(piv_cols) < k:
        return None
    X = np.zeros((k, w), dtype=np.int8)
    for r, col in enumerate(piv_cols):
        X[col] = aug[r, k:]
    return X


def run(params: dict) -> dict:
    """Single entry point required by docs/JOB_SPEC.md."""
    seed = _as_int(params, "seed", 901)
    experiment_mode = str(params.get("experiment_mode", "vt_plus_outer")).strip().lower()
    k_blocks = max(1, _as_int(params, "k_blocks", 4))
    block_info_bits = max(1, _as_int(params, "block_info_bits", 8))
    target_rate = _as_float(params, "target_rate", 0.5)
    ins_rate = _as_float(params, "ins_rate", 0.0)
    del_rate = _as_float(params, "del_rate", 0.02)
    sub_rate = _as_float(params, "sub_rate", 0.0)
    trials = max(1, _as_int(params, "trials", 400))

    if not (0.0 < target_rate <= 1.0):
        raise ValueError("target_rate must be in (0, 1]")
    for rname, rval in (("ins_rate", ins_rate), ("del_rate", del_rate), ("sub_rate", sub_rate)):
        if not (0.0 <= rval < 1.0):
            raise ValueError(f"{rname} must be in [0, 1)")

    rng = np.random.default_rng(seed)

    if experiment_mode == "hamming_inner":
        block_info_bits = 4  # [7, 4, 3] Hamming block

    info_bits_total = k_blocks * block_info_bits
    if experiment_mode in ("uncoded", "vt_inner", "hamming_inner"):
        n_blocks = k_blocks
    else:
        n_blocks = max(k_blocks, int(round(k_blocks / target_rate)))

    t_enc = time.perf_counter()
    G_outer = _build_outer_gf2_matrix(k_blocks, n_blocks, rng)
    encode_time_ms = (time.perf_counter() - t_enc) * 1000.0

    detected_errors = 0
    corrupted_trials = 0
    corrected_trials = 0
    undetected_errors = 0
    edit_dist_sum = 0
    sent_bits_total = 0
    t_dec_start = time.perf_counter()

    for _ in range(trials):
        info_mat = rng.integers(0, 2, size=(k_blocks, block_info_bits), dtype=np.int8)
        encoded_blocks = (info_mat.T @ G_outer) % 2  # shape (block_info_bits, n_blocks)

        strands_sent: list[list[int]] = []
        strands_recv: list[list[int]] = []
        trial_corrupted = False
        trial_detected = False

        surviving_rows: list[np.ndarray] = []
        surviving_vals: list[list[int]] = []

        for j in range(n_blocks):
            payload = [int(x) for x in encoded_blocks[:, j]]
            if experiment_mode in ("vt_inner", "vt_plus_outer"):
                tx = _vt_encode_systematic_approx(payload)
            elif experiment_mode == "hamming_inner":
                tx = _hamming_encode_4(payload)
            else:
                tx = payload

            rx = _apply_ids_channel(tx, ins_rate, del_rate, sub_rate, rng)
            strands_sent.append(tx)
            strands_recv.append(rx)
            if rx != tx:
                trial_corrupted = True
            edit_dist_sum += _edit_distance(tx, rx)

            # Inner detection & decoding
            if experiment_mode in ("vt_inner", "vt_plus_outer"):
                det, dec_cw = _vt_detect_and_decode(rx, len(tx))
                if det:
                    trial_detected = True
                if dec_cw is not None:
                    surviving_rows.append(G_outer[:, j])
                    surviving_vals.append(_vt_extract_info(dec_cw, block_info_bits))
            elif experiment_mode == "hamming_inner":
                det, dec_info = _hamming_detect_and_decode(rx)
                if det:
                    trial_detected = True
                if dec_info is not None:
                    surviving_rows.append(G_outer[:, j])
                    surviving_vals.append(dec_info)
            else:
                # Outer-only or uncoded: detect length mismatch (indels) or parity failure
                if len(rx) != len(tx):
                    trial_detected = True
                else:
                    surviving_rows.append(G_outer[:, j])
                    surviving_vals.append(rx)

        if len(strands_sent) > 0 and sent_bits_total == 0:
            sent_bits_total = sum(len(s) for s in strands_sent)

        # Outer GF(2) decoding / check
        recovered_ok = False
        if len(surviving_rows) >= k_blocks:
            A = np.stack(surviving_rows, axis=0)
            B = np.array(surviving_vals, dtype=np.int8)
            X = _solve_gf2(A[:k_blocks], B[:k_blocks])
            # If first k_blocks are rank-deficient or if more surviving rows exist, try all surviving rows
            if X is None and len(surviving_rows) > k_blocks:
                X = _solve_gf2(A, B)
            if X is not None:
                # Verify consistency against any extra surviving strands (outer error detection)
                pred_all = (X.T @ G_outer) % 2
                consistent = True
                if len(surviving_rows) > k_blocks:
                    re_enc = (A @ X) % 2
                    if not np.array_equal(re_enc, B):
                        consistent = False
                        trial_detected = True
                if consistent and np.array_equal(X, info_mat):
                    recovered_ok = True
                elif not consistent:
                    recovered_ok = False
            else:
                trial_detected = True
        else:
            trial_detected = True

        if trial_corrupted:
            corrupted_trials += 1
            if trial_detected:
                detected_errors += 1
            elif not recovered_ok:
                undetected_errors += 1

        if recovered_ok:
            corrected_trials += 1

    nominal_rate = info_bits_total / sent_bits_total
    decode_time_ms = (time.perf_counter() - t_dec_start) * 1000.0
    detection_rate = (detected_errors / corrupted_trials) if corrupted_trials > 0 else 1.0
    correction_rate = corrected_trials / trials
    undetected_error_rate = (undetected_errors / corrupted_trials) if corrupted_trials > 0 else 0.0
    effective_goodput_rate = nominal_rate * correction_rate
    mean_edit_distance = edit_dist_sum / (trials * n_blocks)

    return {
        "experiment_mode": experiment_mode,
        "info_bits": int(info_bits_total),
        "sent_bits": int(sent_bits_total),
        "nominal_rate": round(nominal_rate, 9),
        "encode_time_ms": round(encode_time_ms, 6),
        "decode_time_ms": round(decode_time_ms, 6),
        "ins_rate": round(ins_rate, 9),
        "del_rate": round(del_rate, 9),
        "sub_rate": round(sub_rate, 9),
        "detection_rate": round(detection_rate, 9),
        "correction_rate": round(correction_rate, 9),
        "undetected_error_rate": round(undetected_error_rate, 9),
        "effective_goodput_rate": round(effective_goodput_rate, 9),
        "mean_edit_distance": round(mean_edit_distance, 9),
        "trials": int(trials),
    }
