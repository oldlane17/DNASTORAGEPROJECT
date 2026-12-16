"""
Chapter 1 & Chapter 2: Alphabets, Metrics, Subsequences, and Edit/Levenshtein Distances.

Based on "Coding Theory Meets Molecular Biology" (Daniella Bar-Lev, Fall 2026),
Chapters 1-2:
  - Hamming metric d_H and Hamming ball volume V_q(n, t) (Sec. 1.3.2)
  - Longest common subsequence LCS(x, y) via O(|x||y|) DP (Sec. 2.2)
  - Shortest common supersequence SCS(x, y) via LCS-SCS identity (Theorem 2.5)
  - Levenshtein (indel) distance d_L = |x| + |y| - 2*LCS(x, y) (Proposition 2.7)
  - Edit distance d_E (insertions, deletions, substitutions) (Definition 2.6)
  - Fixed-length Levenshtein distance d_FLL = n - LCS(x, y) (Sec. 2.3)
"""

from __future__ import annotations

from math import comb
from typing import Sequence, TypeVar

T = TypeVar("T")

DNA_ALPHABET = ("A", "C", "G", "T")


def hamming_distance(x: Sequence[T], y: Sequence[T]) -> int:
    """Return Hamming distance d_H(x, y) for equal-length sequences."""
    if len(x) != len(y):
        raise ValueError(f"Sequences must have equal length ({len(x)} != {len(y)})")
    return sum(1 for a, b in zip(x, y) if a != b)


def hamming_weight(x: Sequence[int]) -> int:
    """Return Hamming weight wt_H(x) = |{i : x_i != 0}|."""
    return sum(1 for v in x if v != 0)


def hamming_ball_size(q: int, n: int, t: int) -> int:
    """Return V_q(n, t) = sum_{i=0}^t C(n, i) (q - 1)^i (Sec. 1.3.2)."""
    if q < 2 or n < 0 or t < 0:
        raise ValueError("Require q >= 2, n >= 0, t >= 0")
    limit = min(t, n)
    return sum(comb(n, i) * ((q - 1) ** i) for i in range(limit + 1))


def is_subsequence(z: Sequence[T], x: Sequence[T]) -> bool:
    """Return True iff z is a subsequence of x (z <= x, Definition 2.1)."""
    it = iter(x)
    return all(ch in it for ch in z)


def lcs_length(x: Sequence[T], y: Sequence[T]) -> int:
    """Compute LCS(x, y) in O(|x| * |y|) time via dynamic programming (Sec. 2.2)."""
    m, n = len(x), len(y)
    if m < n:
        x, y = y, x
        m, n = n, m
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        xi = x[i - 1]
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if xi == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def one_lcs(x: str, y: str) -> str:
    """Return one longest common subsequence of strings x and y."""
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = dp[i - 1][j] if dp[i - 1][j] >= dp[i][j - 1] else dp[i][j - 1]
    out: list[str] = []
    i, j = m, n
    while i > 0 and j > 0:
        if x[i - 1] == y[j - 1]:
            out.append(x[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return "".join(reversed(out))


def scs_length(x: Sequence[T], y: Sequence[T]) -> int:
    """Return SCS(x, y) = |x| + |y| - LCS(x, y) (Theorem 2.5)."""
    return len(x) + len(y) - lcs_length(x, y)


def one_scs(x: str, y: str) -> str:
    """Construct one shortest common supersequence using the Theorem 2.5 alignment."""
    z = one_lcs(x, y)
    out: list[str] = []
    ix = 0
    iy = 0
    for ch in z:
        while ix < len(x) and x[ix] != ch:
            out.append(x[ix])
            ix += 1
        while iy < len(y) and y[iy] != ch:
            out.append(y[iy])
            iy += 1
        out.append(ch)
        ix += 1
        iy += 1
    out.append(x[ix:])
    out.append(y[iy:])
    return "".join(out)


def levenshtein_distance(x: Sequence[T], y: Sequence[T]) -> int:
    """
    Return the insertion-deletion (Levenshtein) distance d_L(x, y)
    using Proposition 2.7: d_L(x, y) = |x| + |y| - 2 * LCS(x, y).
    """
    return len(x) + len(y) - 2 * lcs_length(x, y)


def fll_distance(x: Sequence[T], y: Sequence[T]) -> int:
    """
    Return the fixed-length Levenshtein distance d_FLL(x, y) = n - LCS(x, y) (Sec. 2.3).
    """
    if len(x) != len(y):
        raise ValueError(f"FLL distance requires equal-length words ({len(x)} != {len(y)})")
    return len(x) - lcs_length(x, y)


def edit_distance(x: Sequence[T], y: Sequence[T]) -> int:
    """
    Return edit distance d_E(x, y) allowing insertions, deletions, and substitutions,
    each with unit cost (Definition 2.6).
    """
    m, n = len(x), len(y)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        xi = x[i - 1]
        for j in range(1, n + 1):
            cost = 0 if xi == y[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost # match / substitution
            )
        prev = curr
    return prev[n]
