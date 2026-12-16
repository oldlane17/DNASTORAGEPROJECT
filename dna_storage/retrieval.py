"""
Chapters 6 & 7: Unordered Strands, Clustering-Correcting Codes, and Sequence Reconstruction.

Based on "Coding Theory Meets Molecular Biology" (Daniella Bar-Lev, Fall 2026):
  - Chapter 6:
      * Unordered-set channel space X_{M, L} and redundancy (eqs. 6.1-6.3)
      * Indexing redundancy r_index(M, L) and indexed MDS code C_ind(M, L, delta)
        (Theorem 6.6: s + 2t <= delta, or s + t <= delta for pure indels)
      * (e, d) clustering-correcting codes (Definition 6.7, Theorem 6.9)
      * Shinkar et al. explicit 1-bit (1, d) CCC encoder & decoder (Theorem 6.11)
  - Chapter 7:
      * Sequence reconstruction threshold N >= nu(C; W) + 1 (Theorem 7.1)
      * Exact Hamming ball intersection |B_t^H(x) intersect B_t^H(x')| (Theorem 7.5, eq. 7.6)
      * Coordinatewise majority for q+1 outputs in B_1^H(x) (Theorem 7.4)
      * Yaakobi-Bruck reconstruction from 7 outputs with <= 2 substitutions (Algorithm 1)
      * Type-A-confusable pairs (Definition 7.10, Theorem 7.11)
      * Uncoded 3-output single-deletion reconstruction (Corollary 7.12, Example 7.13)
      * Bounded-period 2-output single-deletion code C_D(n, P; c, d) (Theorem 7.15)
"""

from __future__ import annotations

from math import ceil, comb, factorial, log
from typing import Callable, Sequence

from .metrics import hamming_ball_size, hamming_distance
from .sync_channels import deletion_ball, insertion_ball


# ---------------------------------------------------------------------------
# Chapter 6: Unordered-Set Channel & Indexed Outer Codes
# ---------------------------------------------------------------------------

def unordered_set_space_size(q: int, L: int, M: int) -> int:
    """Return |X_{M, L}| = C(q^L, M) (eq. 6.2)."""
    return comb(q**L, M)


def indexing_redundancy(q: int, M: int, L: int) -> float:
    """
    Return q-ary indexing redundancy r_index(M, L) relative to X_{M, L} (eq. 6.6):
        r_index(M, L) = log_q C(q^L, M) - M * (L - ceil(log_q M)).
    """
    if M < 1 or L < 1 or q < 2:
        raise ValueError("Require q >= 2, M >= 1, L >= 1")
    m = ceil(log(M, q)) if M > 1 else 0
    if m >= L:
        raise ValueError(f"Sequence length L={L} must exceed index length m={m}")
    # Compute log_q C(q^L, M) via sum_{j=0}^{M-1} log_q((q^L - j) / (j + 1)) to avoid huge ints
    qL = q**L
    log_space = sum(log((qL - j) / (j + 1), q) for j in range(M))
    return log_space - M * (L - m)


def indexed_mds_correctable(s: int, t: int, delta: int, pure_indel: bool = False) -> bool:
    """
    Check Theorem 6.6 recovery condition for C_ind(M, L, delta):
      - General errors: s + 2t <= delta
      - Pure insertions or pure deletions: s + t <= delta
    """
    return (s + t <= delta) if pure_indel else (s + 2 * t <= delta)


def check_clustering_constraint(data_fields: Sequence[Sequence[int]], e: int, d: int) -> bool:
    """
    Verify Definition 6.7: for all distinct indices i, j in [0, M-1],
        d_H(a_i, a_j) <= e  ==>  d_H(u_i, u_j) >= d,
    where a_i is the m-bit binary representation of i.
    """
    M = len(data_fields)
    if M == 0 or (M & (M - 1)) != 0:
        raise ValueError("M must be a power of 2")
    for i in range(M):
        for j in range(i + 1, M):
            if (i ^ j).bit_count() <= e:
                if hamming_distance(data_fields[i], data_fields[j]) < d:
                    return False
    return True


def _int_to_bits(val: int, width: int) -> list[int]:
    return [(val >> (width - 1 - b)) & 1 for b in range(width)]


def _bits_to_int(bits: Sequence[int]) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | (int(b) & 1)
    return val


def _rank_weight_le_d_minus_1(vec: Sequence[int], d: int) -> int:
    """Bijective index (0..V2(ell, d-1)-1) of a binary vector of Hamming weight <= d-1."""
    ell = len(vec)
    ones = [idx for idx, b in enumerate(vec) if b]
    w = len(ones)
    if w >= d:
        raise ValueError(f"Weight {w} >= d={d}")
    offset = sum(comb(ell, r) for r in range(w))
    # Combinadic ranking over sorted positions in 0..ell-1
    rank = 0
    prev = -1
    rem = w
    for pos in ones:
        for skipped in range(prev + 1, pos):
            rank += comb(ell - 1 - skipped, rem - 1)
        prev = pos
        rem -= 1
    return offset + rank


def _unrank_weight_le_d_minus_1(code_val: int, ell: int, d: int) -> list[int]:
    """Inverse of `_rank_weight_le_d_minus_1`."""
    w = 0
    rem_val = code_val
    while w < d:
        cnt = comb(ell, w)
        if rem_val < cnt:
            break
        rem_val -= cnt
        w += 1
    if w >= d:
        raise ValueError("Difference code out of range")
    out = [0] * ell
    pos = 0
    rem = w
    while rem > 0:
        c = comb(ell - 1 - pos, rem - 1)
        if rem_val < c:
            out[pos] = 1
            rem -= 1
        else:
            rem_val -= c
        pos += 1
    return out


def ccc_one_bit_params(m: int, d: int, ell: int) -> tuple[int, int, int]:
    """
    Compute minimal repelling-field length `h`, `r_pos`, and `r_diff` for Theorem 6.11,
    validating Lemma 6.10 (2^h > m * V_2(h, d-1)) and eq. (6.14).
    """
    if m < 2 or d < 1:
        raise ValueError("Require m >= 2 and d >= 1")
    r_pos = (m - 1).bit_length()
    v_diff = hamming_ball_size(2, ell, d - 1)
    r_diff = (v_diff - 1).bit_length() if v_diff > 1 else 1
    h = 1
    while h <= ell:
        if (1 << h) > m * hamming_ball_size(2, h, d - 1):
            break
        h += 1
    else:
        raise ValueError(f"No h <= ell={ell} satisfies 2^h > m*V_2(h, d-1)")
    if m + h + r_pos + r_diff + 1 > ell:
        raise ValueError(
            f"Length condition (6.14) violated: {m}+{h}+{r_pos}+{r_diff}+1 > ell={ell}"
        )
    return h, r_pos, r_diff


def ccc_one_bit_encode(
    v_blocks: Sequence[Sequence[int]],
    v_last: Sequence[int],
    d: int = 2,
) -> list[list[int]]:
    """
    Shinkar et al. explicit 1-bit (1, d) clustering-correcting encoder (Theorem 6.11).
    Input: M - 1 vectors of length `ell` and v_{M-1} of length `ell - 1`.
    Output: M data fields u_0, ..., u_{M-1} of length `ell` satisfying (1, d)-CCC.
    """
    M = len(v_blocks) + 1
    if M < 4 or (M & (M - 1)) != 0:
        raise ValueError("M = len(v_blocks) + 1 must be a power of 2 >= 4")
    m = M.bit_length() - 1
    ell = len(v_blocks[0])
    if len(v_last) != ell - 1:
        raise ValueError(f"v_last must have length ell - 1 = {ell - 1}")
    h, r_pos, r_diff = ccc_one_bit_params(m, d, ell)

    u = [list(v) for v in v_blocks] + [list(v_last) + [0]]
    p = M - 1

    # Field slices inside each length-ell data field:
    # [0:m] pointer | [m:m+h] repelling | [m+h:m+h+r_pos] diff_pos | [m+h+r_pos:m+h+r_pos+r_diff] diff_vec | [-1] flag
    rep_start = m
    pos_start = m + h
    diff_start = m + h + r_pos

    while True:
        bad_pair: tuple[int, int] | None = None
        for i in range(M):
            for bit in range(m):
                j = i ^ (1 << bit)
                if i < j and hamming_distance(u[i], u[j]) < d:
                    bad_pair = (i, j)
                    break
            if bad_pair is not None:
                break
        if bad_pair is None:
            break

        i, j = bad_pair
        # Differing coordinate between a_i and a_j (0..m-1 from MSB)
        diff_idx_bit = (i ^ j).bit_length() - 1
        kappa = (m - 1) - diff_idx_bit
        e_vec = [(u[i][t] ^ u[j][t]) & 1 for t in range(ell)]
        e_code = _rank_weight_le_d_minus_1(e_vec, d)

        # Find repelling vector w_i in {0,1}^h with d_H(w_i, neighbor repelling field) >= d
        neighbor_reps = [u[i ^ (1 << b)][rep_start : rep_start + h] for b in range(m)]
        w_i: list[int] | None = None
        for cand_int in range(1 << h):
            cand = _int_to_bits(cand_int, h)
            if all(hamming_distance(cand, nr) >= d for nr in neighbor_reps):
                w_i = cand
                break
        if w_i is None:
            raise RuntimeError("Repelling vector search failed despite Lemma 6.10")

        # Write a_i in pointer field of u_p and set its flag to 1
        u[p][:m] = _int_to_bits(i, m)
        u[p][-1] = 1

        # Update u_i with w_i, kappa, and e_code
        u[i][rep_start : rep_start + h] = w_i
        u[i][pos_start : pos_start + r_pos] = _int_to_bits(kappa, r_pos)
        u[i][diff_start : diff_start + r_diff] = _int_to_bits(e_code, r_diff)
        p = i

    # Termination: store first m bits of v_{M-1} in pointer field of u_p, flag = 0
    u[p][:m] = list(v_last[:m])
    u[p][-1] = 0
    return u


def ccc_one_bit_decode(u_fields: Sequence[Sequence[int]], d: int = 2) -> tuple[list[list[int]], list[int]]:
    """
    Invert `ccc_one_bit_encode` (Proof of Theorem 6.11, p. 75-76).
    Returns (v_blocks, v_last).
    """
    M = len(u_fields)
    m = M.bit_length() - 1
    ell = len(u_fields[0])
    h, r_pos, r_diff = ccc_one_bit_params(m, d, ell)
    pos_start = m + h
    diff_start = m + h + r_pos

    u = [list(row) for row in u_fields]

    if u[M - 1][-1] == 0 and True:
        # Check if zero replacements occurred: wait - if u[M-1] flag is 0 and no chain?
        # Wait: if >= 1 replacements occurred, u[M-1][-1] == 1; if 0 replacements, p == M-1 and flag == 0.
        if len(u) > 0:
            pass

    if u[M - 1][-1] == 0:
        return u[: M - 1], u[M - 1][:-1]

    # Follow replacement chain u_{M-1} -> i_1 -> i_2 -> ... -> i_k
    chain: list[int] = []
    cur = _bits_to_int(u[M - 1][:m])
    while True:
        chain.append(cur)
        if u[cur][-1] == 0:
            break
        cur = _bits_to_int(u[cur][:m])

    saved_v_last_prefix = list(u[chain[-1]][:m])

    # Reverse chain from i_k down to i_2, then restore u_{M-1}'s prefix/flag, then reverse i_1
    def _restore_node(idx: int) -> None:
        kappa = _bits_to_int(u[idx][pos_start : pos_start + r_pos])
        e_code = _bits_to_int(u[idx][diff_start : diff_start + r_diff])
        neighbor = idx ^ (1 << (m - 1 - kappa))
        e_vec = _unrank_weight_le_d_minus_1(e_code, ell, d)
        u[idx] = [(u[neighbor][t] ^ e_vec[t]) & 1 for t in range(ell)]

    for idx in reversed(chain[1:]):
        _restore_node(idx)

    u[M - 1][:m] = saved_v_last_prefix
    u[M - 1][-1] = 0
    _restore_node(chain[0])

    return u[: M - 1], u[M - 1][:-1]


# ---------------------------------------------------------------------------
# Chapter 7: Sequence Reconstruction from Multiple Channel Outputs
# ---------------------------------------------------------------------------

def hamming_ball_intersection_size(q: int, n: int, d: int, t: int) -> int:
    """
    Return exact |B_t^H(x) intersect B_t^H(x')| for distinct x, x' in Sigma_q^n
    at Hamming distance d = d_H(x, x') (Theorem 7.5, eq. 7.6).
    """
    if d <= 0:
        raise ValueError("Centers must be distinct (d >= 1)")
    max_e = min(n - d, t - (d + 1) // 2)
    if max_e < 0:
        return 0
    total = 0
    for e in range(max_e + 1):
        outer = comb(n - d, e) * ((q - 1) ** e)
        inner = 0
        for a in range(d + 1):
            for b in range(d - a + 1):
                c = d - a - b
                if b + c + e <= t and a + c + e <= t:
                    mult = factorial(d) // (factorial(a) * factorial(b) * factorial(c))
                    inner += mult * ((q - 2) ** c)
        total += outer * inner
    return total


def reconstruct_single_substitution_majority(reads: Sequence[str]) -> str:
    """
    Theorem 7.4: Given q+1 distinct outputs in B_1^H(x), coordinatewise majority
    reconstructs x.
    """
    if not reads:
        raise ValueError("reads must be non-empty")
    n = len(reads[0])
    out: list[str] = []
    for j in range(n):
        counts: dict[str, int] = {}
        for r in reads:
            counts[r[j]] = counts.get(r[j], 0) + 1
        out.append(max(counts.items(), key=lambda kv: kv[1])[0])
    return "".join(out)


def yaakobi_bruck_reconstruct(
    reads: Sequence[str],
    dec1: Callable[[str], str | None],
) -> str | None:
    """
    Algorithm 1 (Proposition 7.8): Reconstruct binary codeword from 7 distinct reads
    each with <= 2 substitutions using at most 4 calls to a 1-substitution decoder `dec1`.
    """
    if len(reads) < 2:
        raise ValueError("Need at least 2 distinct reads")
    for k in (0, 1):
        cand = dec1(reads[k])
        if cand is not None and all(hamming_distance(cand, r) <= 2 for r in reads):
            return cand

    y1, y2 = reads[0], reads[1]
    diff_i = next((i for i in range(len(y1)) if y1[i] != y2[i]), None)
    if diff_i is None:
        return None
    z1 = y1[:diff_i] + y2[diff_i] + y1[diff_i + 1 :]
    z2 = y2[:diff_i] + y1[diff_i] + y2[diff_i + 1 :]
    for zk in (z1, z2):
        cand = dec1(zk)
        if cand is not None and all(hamming_distance(cand, r) <= 2 for r in reads):
            return cand
    return None


def is_type_a_confusable(x: str, y: str) -> bool:
    """
    Check Definition 7.10: whether distinct x, y of equal length are Type-A-confusable
    (i.e. |D_1(x) intersect D_1(y)| = 2 when d_H(x, y) >= 2).
    """
    if len(x) != len(y) or x == y:
        return False
    diffs = [idx for idx, (a, b) in enumerate(zip(x, y)) if a != b]
    i, j = diffs[0], diffs[-1]
    if i == j:
        return False
    block_x = x[i : j + 1]
    block_y = y[i : j + 1]
    a, b = block_x[0], block_x[1]
    if a == b:
        return False
    expected_x = "".join(a if k % 2 == 0 else b for k in range(len(block_x)))
    expected_y = "".join(b if k % 2 == 0 else a for k in range(len(block_y)))
    return block_x == expected_x and block_y == expected_y


def reconstruct_three_single_deletions(
    y1: str,
    y2: str,
    y3: str,
    alphabet: Sequence[str] = ("0", "1"),
) -> str:
    """
    Corollary 7.12 reconstruction procedure: every sequence in Sigma_q^n is uniquely
    reconstructed from any 3 distinct single-deletion outputs y1, y2, y3.
    """
    if len({y1, y2, y3}) != 3 or not (len(y1) == len(y2) == len(y3)):
        raise ValueError("Require 3 distinct equal-length single-deletion outputs")
    for cand in insertion_ball(y1, 1, alphabet=alphabet):
        d_ball = deletion_ball(cand, 1)
        if y2 in d_ball and y3 in d_ball:
            return cand
    raise ValueError("No common ancestor exists for the provided 3 outputs")


def inversions(seq: Sequence[int]) -> int:
    """Return Inv(x) = |{(i, j) : 1 <= i < j <= n, x_i > x_j}| (Sec. 7.2)."""
    inv = 0
    for i in range(len(seq)):
        xi = seq[i]
        for j in range(i + 1, len(seq)):
            if xi > seq[j]:
                inv += 1
    return inv


def has_bounded_period_1_2(seq: Sequence[int], max_period_len: int) -> bool:
    """
    Return True iff `seq` belongs to R_q(n, 2, P): no substring of length P+1
    has period 1 or 2 (Lemma 7.14).
    """
    P = max_period_len
    n = len(seq)
    if n <= P:
        return True
    for start in range(n - P):
        sub = seq[start : start + P + 1]
        if all(sub[k] == sub[k + 2] for k in range(P - 1)):
            return False
    return True


def is_in_two_read_deletion_code(seq: Sequence[int], q: int, P: int, c: int, d: int) -> bool:
    """Check membership in C_D(n, P; c, d) from Theorem 7.15 (eq. 7.10)."""
    if P < 2 or P % 2 != 0:
        raise ValueError("P must be an even integer >= 2")
    if not has_bounded_period_1_2(seq, P):
        return False
    if inversions(seq) % (1 + P // 2) != c:
        return False
    if sum(seq) % q != d:
        return False
    return True
