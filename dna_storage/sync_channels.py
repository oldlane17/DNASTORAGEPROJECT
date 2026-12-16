"""
Chapters 3, 4 & 5: Insertion/Deletion Balls, Upper Bounds, and Varshamov-Tenengolts Codes.

Based on "Coding Theory Meets Molecular Biology" (Daniella Bar-Lev, Fall 2026):
  - Chapter 3:
      * Exact t-insertion ball I_t(x) and size I_q(n, t) (Theorem 3.1)
      * Exact t-deletion ball D_t(x), run count r(x) = |D_1(x)| (Theorem 3.3)
      * Binary derivatives x', x'' and exact |D_2(x)| formula (Theorem 3.6)
      * Extremal deletion-ball size M_q(n, t) (eqs. 3.3, 3.4)
  - Chapter 4:
      * Singleton-type bound q^(n-t) (Proposition 4.1)
      * Insertion-ball sphere-packing bound q^(n+t) / I_q(n, t) (Theorem 4.3)
      * Kulkarni-Kiyavash single-deletion fractional-transversal bound (Theorem 4.11)
  - Chapter 5:
      * Binary Varshamov-Tenengolts codes VT_a(n) and syndrome S(x) (Definition 5.1)
      * Exact single-deletion decoder (Theorem 5.2)
      * Exact single-insertion decoder (Exercise 5.9)
      * Exact cardinality |VT_a(n)| via Sloane's formula (eqs. 5.4, 5.5)
"""

from __future__ import annotations

from itertools import combinations, product
from math import comb, gcd
from typing import Iterable, Sequence

from .metrics import DNA_ALPHABET, hamming_weight


def num_runs(x: Sequence[object]) -> int:
    """Return r(x), the number of maximal constant runs in x (Definition 3.2)."""
    if len(x) == 0:
        return 0
    runs = 1
    prev = x[0]
    for sym in x[1:]:
        if sym != prev:
            runs += 1
            prev = sym
    return runs


def deletion_ball(x: str, t: int) -> set[str]:
    """Return the exact t-deletion ball D_t(x) of distinct length-(n-t) subsequences."""
    n = len(x)
    if t < 0 or t > n:
        raise ValueError(f"t={t} must satisfy 0 <= t <= len(x)={n}")
    if t == 0:
        return {x}
    keep = n - t
    out: set[str] = set()
    for idxs in combinations(range(n), keep):
        out.add("".join(x[i] for i in idxs))
    return out


def insertion_ball(x: str, t: int, alphabet: Sequence[str] = ("0", "1")) -> set[str]:
    """Return the exact t-insertion ball I_t(x) over `alphabet`."""
    if t < 0:
        raise ValueError("t must be >= 0")
    if t == 0:
        return {x}
    cur = {x}
    for _ in range(t):
        nxt: set[str] = set()
        for w in cur:
            # Canonical generation without duplicates (Chapter 7, p. 90-91)
            for sym in alphabet:
                nxt.add(sym + w)
            for i, ch in enumerate(w):
                prefix = w[: i + 1]
                suffix = w[i + 1 :]
                for sym in alphabet:
                    if sym != ch:
                        nxt.add(prefix + sym + suffix)
        cur = nxt
    return cur


def insertion_ball_size(q: int, n: int, t: int) -> int:
    """Return exact |I_t(x)| = I_q(n, t) = sum_{i=0}^t C(n+t, i) (q-1)^i (Theorem 3.1)."""
    if q < 1 or n < 0 or t < 0:
        raise ValueError("Require q >= 1, n >= 0, t >= 0")
    return sum(comb(n + t, i) * ((q - 1) ** i) for i in range(t + 1))


def binary_derivative(x: Sequence[int]) -> list[int]:
    """Return x' = (x_1+x_2, ..., x_{n-1}+x_n) over F_2 (Definition 3.4)."""
    return [(int(x[i]) ^ int(x[i + 1])) & 1 for i in range(len(x) - 1)]


def binary_two_deletion_ball_size(x: str | Sequence[int]) -> int:
    """
    Compute exact |D_2(x)| for binary x of length n >= 2 using Rains-Sloane
    formula (Theorem 3.6):
        |D_2(x)| = C(r(x)+1, 2) - (2*wt_H(x') - wt_H(x'')).
    """
    bits = [int(c) for c in x]
    if len(bits) < 2:
        raise ValueError("Theorem 3.6 requires len(x) >= 2")
    if any(b not in (0, 1) for b in bits):
        raise ValueError("Input must be binary")
    r = num_runs(bits)
    d1 = binary_derivative(bits)
    d2 = binary_derivative(d1)
    delta = 2 * hamming_weight(d1) - hamming_weight(d2)
    return comb(r + 1, 2) - delta


def max_deletion_ball_size(q: int, n: int, t: int) -> int:
    """
    Compute M_q(n, t) = max_{x in Sigma_q^n} |D_t(x)| via Hirschberg-Regnier
    recurrence (eq. 3.3 / 3.4).
    """
    if t < 0 or n < 0:
        raise ValueError("n and t must be >= 0")
    if t > n:
        return 0
    if q == 1 or t == 0 or t == n:
        return 1
    if q == 2:
        return sum(comb(n - t, i) for i in range(t + 1))
    memo: dict[tuple[int, int, int], int] = {}

    def _m(qq: int, nn: int, tt: int) -> int:
        if tt > nn:
            return 0
        if qq == 1 or tt == 0 or tt == nn:
            return 1
        key = (qq, nn, tt)
        if key not in memo:
            memo[key] = sum(comb(nn - tt, i) * _m(qq - 1, tt, tt - i) for i in range(tt + 1))
        return memo[key]

    return _m(q, n, t)


def insertion_sphere_packing_bound(q: int, n: int, t: int) -> int:
    """Upper bound |C| <= q^(n+t) // I_q(n, t) (Theorem 4.3)."""
    return (q ** (n + t)) // insertion_ball_size(q, n, t)


def kulkarni_kiyavash_single_deletion_bound(q: int, n: int) -> int:
    """
    Kulkarni-Kiyavash upper bound for q-ary single-deletion codes (Theorem 4.11):
        |C| <= floor((q^n - q) / ((q - 1)(n - 1))).
    """
    if q < 2 or n < 2:
        raise ValueError("Require q >= 2 and n >= 2")
    return (q**n - q) // ((q - 1) * (n - 1))


# ---------------------------------------------------------------------------
# Chapter 5: Binary Varshamov-Tenengolts (VT) Codes
# ---------------------------------------------------------------------------

def vt_syndrome(x: str | Sequence[int]) -> int:
    """Compute S(z) = sum_{i=1}^m i * z_i (1-indexed, Sec. 5)."""
    return sum((i + 1) * int(bit) for i, bit in enumerate(x))


def vt_code(n: int, a: int = 0) -> list[str]:
    """Enumerate all codewords in VT_a(n) (Definition 5.1)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if not (0 <= a <= n):
        raise ValueError(f"a={a} must be in 0..{n}")
    mod = n + 1
    out: list[str] = []
    for bits in product("01", repeat=n):
        w = "".join(bits)
        if vt_syndrome(w) % mod == a:
            out.append(w)
    return out


def vt_decode_deletion(y: str, a: int = 0) -> str:
    """
    Exact single-deletion decoder for VT_a(n) (Theorem 5.2, p. 51).
    Given y of length n-1, returns the unique codeword x in VT_a(n) with y in D_1(x).
    """
    n = len(y) + 1
    if not (0 <= a <= n):
        raise ValueError(f"a={a} must be in 0..{n}")
    if any(ch not in ("0", "1") for ch in y):
        raise ValueError("y must be a binary string")

    w = y.count("1")
    delta = (a - vt_syndrome(y)) % (n + 1)

    if delta <= w:
        # Deleted symbol was 0; insert 0 with exactly `delta` ones to its right.
        ones_right = 0
        insert_pos = len(y)
        for pos in range(len(y), -1, -1):
            if ones_right == delta:
                insert_pos = pos
                break
            if pos > 0 and y[pos - 1] == "1":
                ones_right += 1
        return y[:insert_pos] + "0" + y[insert_pos:]

    # Deleted symbol was 1; insert 1 with exactly (delta - w - 1) zeros to its left.
    zeros_needed = delta - w - 1
    zeros_left = 0
    insert_pos = 0
    for pos in range(len(y) + 1):
        if zeros_left == zeros_needed:
            insert_pos = pos
            break
        if pos < len(y) and y[pos] == "0":
            zeros_left += 1
    return y[:insert_pos] + "1" + y[insert_pos:]


def vt_decode_insertion(y: str, a: int = 0) -> str:
    """
    Exact single-insertion decoder for VT_a(n) (Corollary 5.4 / Exercise 5.9).
    Given y of length n+1, returns the unique codeword x in VT_a(n) with x in D_1(y).
    """
    n = len(y) - 1
    if n < 1:
        raise ValueError("len(y) must be >= 2")
    if not (0 <= a <= n):
        raise ValueError(f"a={a} must be in 0..{n}")
    if any(ch not in ("0", "1") for ch in y):
        raise ValueError("y must be a binary string")

    w = y.count("1")
    delta = (vt_syndrome(y) - a) % (n + 1)

    if delta == 0:
        # Either b=0 after all 1s (y[-1]=='0') or b=1 at position n+1 (y[-1]=='1').
        return y[:-1]
    if delta == w:
        # Either b=0 before all 1s (y[0]=='0') or b=1 before all 0s (y[0]=='1').
        return y[1:]
    if delta < w:
        # Inserted bit is 0 with delta ones to its right.
        ones_right = 0
        for pos in range(len(y) - 1, -1, -1):
            if y[pos] == "0" and ones_right == delta:
                return y[:pos] + y[pos + 1 :]
            if y[pos] == "1":
                ones_right += 1
    else:
        # delta > w: inserted bit is 1 with L_0 = delta - w zeros to its left.
        zeros_needed = delta - w
        zeros_left = 0
        for pos, ch in enumerate(y):
            if ch == "1" and zeros_left == zeros_needed:
                return y[:pos] + y[pos + 1 :]
            if ch == "0":
                zeros_left += 1

    raise ValueError("y is not within one insertion of any codeword in VT_a(n)")


def _euler_phi(m: int) -> int:
    return sum(1 for j in range(1, m + 1) if gcd(j, m) == 1)


def _mobius(m: int) -> int:
    if m == 1:
        return 1
    factors = 0
    d = 2
    temp = m
    while d * d <= temp:
        if temp % d == 0:
            temp //= d
            if temp % d == 0:
                return 0
            factors += 1
        d += 1
    if temp > 1:
        factors += 1
    return -1 if factors % 2 == 1 else 1


def vt_cardinality(n: int, a: int = 0) -> int:
    """
    Compute exact |VT_a(n)| using Sloane's formula (eq. 5.4, p. 54).
    """
    if n < 1 or not (0 <= a <= n):
        raise ValueError("Require n >= 1 and 0 <= a <= n")
    m = n + 1
    total_num = 0
    for d in range(1, m + 1):
        if m % d == 0 and d % 2 == 1:
            g = gcd(d, a)
            q_d = d // g
            mu = _mobius(q_d)
            if mu != 0:
                phi_d = _euler_phi(d)
                phi_q = _euler_phi(q_d)
                total_num += (phi_d * mu * (1 << (m // d))) // phi_q
    return total_num // (2 * m)
