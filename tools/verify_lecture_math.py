#!/usr/bin/env python3
"""
Verify `dna_storage` against worked examples and theorems from:
  Daniella Bar-Lev, "Coding Theory Meets Molecular Biology" (Fall 2026),
and cross-check all self-contained `jobs/*/compute.py` modules against `dna_storage`.
"""

from __future__ import annotations

import importlib.util
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dna_storage import (
    binary_two_deletion_ball_size,
    build_file_generator_matrix,
    ccc_one_bit_decode,
    ccc_one_bit_encode,
    check_clustering_constraint,
    classical_cc_expectation,
    classical_cc_success_prob,
    cols_to_masks,
    count_mixed_columns,
    deletion_ball,
    distinct_indices_pmf,
    edit_distance,
    exact_encoded_symbol_recovery_expectations_gf2,
    exact_target_recovery_expectation_gf2,
    file_dedicated_mds_expectation,
    fll_distance,
    hamming_ball_intersection_size,
    hamming_ball_size,
    hamming_distance,
    hyperbolic_bound_lhs,
    indexing_redundancy,
    insertion_ball,
    insertion_ball_size,
    insertion_sphere_packing_bound,
    is_in_two_read_deletion_code,
    is_type_a_confusable,
    kulkarni_kiyavash_single_deletion_bound,
    lcs_length,
    levenshtein_distance,
    max_deletion_ball_size,
    mds_full_recovery_expectation,
    nonuniform_cc_expectation,
    num_runs,
    one_lcs,
    one_scs,
    random_access_lower_bound,
    reconstruct_single_substitution_majority,
    reconstruct_three_single_deletions,
    recoverable_coords_mask,
    scs_length,
    simulate_file_recovery,
    systematic_global_mds_expectation,
    vbl_mixed_column_threshold,
    vt_cardinality,
    vt_code,
    vt_decode_deletion,
    vt_decode_insertion,
    vt_syndrome,
    yaakobi_bruck_reconstruct,
)


def _load_job(job_type: str):
    path = ROOT / "jobs" / job_type / "compute.py"
    spec = importlib.util.spec_from_file_location(f"job_{job_type}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_chapters_1_to_5() -> None:
    # Ch. 1-2: Example 2.3 & LCS-SCS / Levenshtein / Edit
    x, y = "01010", "00111"
    assert lcs_length(x, y) == 3
    assert scs_length(x, y) == 7
    assert len(one_lcs(x, y)) == 3
    assert len(one_scs(x, y)) == 7
    assert levenshtein_distance(x, y) == 4
    assert fll_distance(x, y) == 2
    assert edit_distance("0", "1") == 1 and levenshtein_distance("0", "1") == 2
    assert hamming_ball_size(2, 3, 1) == 4

    # Ch. 3: Insertion & Deletion balls (Examples & Theorems 3.1, 3.3, 3.6)
    assert insertion_ball("001", 1) == {"0001", "1001", "0101", "0011", "0010"}
    assert len(insertion_ball("001", 1)) == insertion_ball_size(2, 3, 1) == 5
    assert deletion_ball("10011", 1) == {"0011", "1011", "1001"}
    assert len(deletion_ball("10011", 1)) == num_runs("10011") == 3
    assert len(deletion_ball("10101010", 2)) == binary_two_deletion_ball_size("10101010") == 22
    assert len(deletion_ball("0001", 2)) == binary_two_deletion_ball_size("0001") == 2
    assert len(deletion_ball("0011", 2)) == binary_two_deletion_ball_size("0011") == 3
    assert len(deletion_ball("10011", 2)) == binary_two_deletion_ball_size("10011")
    assert max_deletion_ball_size(2, 6, 2) == max(len(deletion_ball(f"{i:06b}", 2)) for i in range(64))

    # Ch. 4: Kulkarni-Kiyavash bound (Theorem 4.11) & Insertion sphere-packing (Theorem 4.3)
    assert kulkarni_kiyavash_single_deletion_bound(2, 4) == 4
    assert insertion_sphere_packing_bound(2, 4, 1) == 5

    # Ch. 5: Varshamov-Tenengolts codes (Example 5.3, Theorem 5.2, Theorem 5.5, eq. 5.4)
    assert vt_syndrome("101101") % 7 == 0
    assert vt_decode_deletion("10101", a=0) == "101101"
    # Perfectness check for n=5, all syndromes a=0..5, both deletions and insertions
    for a in range(6):
        codewords = vt_code(5, a=a)
        assert len(codewords) == vt_cardinality(5, a=a)
        seen_d1: set[str] = set()
        for cw in codewords:
            for d_word in deletion_ball(cw, 1):
                assert d_word not in seen_d1
                seen_d1.add(d_word)
                assert vt_decode_deletion(d_word, a=a) == cw
            for i_word in insertion_ball(cw, 1):
                assert vt_decode_insertion(i_word, a=a) == cw
        assert len(seen_d1) == 1 << 4  # Partition of Sigma_2^{n-1}


def verify_chapters_6_and_7() -> None:
    # Ch. 6: Indexing redundancy & Example 6.8 & 1-bit CCC (Theorem 6.11)
    assert indexing_redundancy(2, 4, 10) > 0
    ex68 = [
        [0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 1],
        [0, 0, 0, 0, 1, 1],
    ]
    assert check_clustering_constraint(ex68, e=1, d=5)

    # Test 1-bit CCC encode/decode round-trip (M=4, ell=14, d=2 as in Figure 6.3)
    rng = np.random.default_rng(123)
    for _ in range(25):
        v_blocks = [rng.integers(0, 2, size=14).tolist() for _ in range(3)]
        v_last = rng.integers(0, 2, size=13).tolist()
        u_fields = ccc_one_bit_encode(v_blocks, v_last, d=2)
        assert check_clustering_constraint(u_fields, e=1, d=2)
        dec_blocks, dec_last = ccc_one_bit_decode(u_fields, d=2)
        assert dec_blocks == v_blocks and dec_last == v_last

    # Ch. 7: Hamming ball intersections (Theorem 7.5), Example 7.9, Example 7.13, Theorem 7.15
    assert hamming_ball_intersection_size(2, 7, d=3, t=2) == 6
    assert hamming_ball_intersection_size(3, 7, d=3, t=2) == 12  # 6*(q-1)
    assert reconstruct_single_substitution_majority(["0000", "1000", "0100"]) == "0000"

    # Example 7.9: [7, 4, 3] Hamming code
    H = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )

    def hamming_dec1(y_str: str) -> str:
        vec = np.array([int(c) for c in y_str], dtype=np.int8)
        syn = tuple(int(v) for v in (H @ vec) % 2)
        if syn == (0, 0, 0):
            return y_str
        col_idx = syn[0] + 2 * syn[1] + 4 * syn[2] - 1
        out = list(y_str)
        out[col_idx] = "1" if out[col_idx] == "0" else "0"
        return "".join(out)

    reads_ex79 = ["1100000", "1001000", "0010010", "0000101", "0101000", "0010100", "0001010"]
    assert yaakobi_bruck_reconstruct(reads_ex79, hamming_dec1) == "0000000"

    # Type-A confusability & 3-deletion reconstruction (Example 7.13)
    assert is_type_a_confusable("0101", "1010")
    assert not is_type_a_confusable("0111", "1110")
    assert reconstruct_three_single_deletions("101", "001", "011") == "0101"

    # Theorem 7.15: C_D(n, P; c, d) excludes Type-A pairs
    n_cd, P_cd = 8, 4
    code_cd = [
        [int(b) for b in f"{i:08b}"]
        for i in range(1 << n_cd)
        if is_in_two_read_deletion_code([int(b) for b in f"{i:08b}"], q=2, P=P_cd, c=0, d=0)
    ]
    for i in range(len(code_cd)):
        s1 = "".join(str(b) for b in code_cd[i])
        for j in range(i + 1, len(code_cd)):
            s2 = "".join(str(b) for b in code_cd[j])
            assert len(deletion_ball(s1, 1) & deletion_ball(s2, 1)) <= 1


def verify_chapter_8_and_jobs() -> None:
    # Example 8.3 & Proposition 8.2
    assert abs(classical_cc_expectation(4, 4) - 25.0 / 3.0) < 1e-12
    assert abs(classical_cc_success_prob(4, 3) - 0.0) < 1e-12
    assert abs(classical_cc_success_prob(4, 4) - 24.0 / 256.0) < 1e-12

    # Example 8.8: (u1, u2, u1 + u2)
    assert abs(mds_full_recovery_expectation(3, 2) - 2.5) < 1e-12
    assert abs(sum(distinct_indices_pmf(5, 3, s) for s in range(6)) - 1.0) < 1e-12

    # Example 8.13 & Theorem 8.14 (Recovery Balance)
    G_ex813 = np.array([[1, 1, 0, 0, 1], [0, 0, 1, 1, 1]], dtype=np.int8)
    e1 = exact_target_recovery_expectation_gf2(G_ex813, 1 << 0)
    e2 = exact_target_recovery_expectation_gf2(G_ex813, 1 << 1)
    assert abs(e1 - 23.0 / 12.0) < 1e-12
    assert abs(e2 - 23.0 / 12.0) < 1e-12
    enc_exps = exact_encoded_symbol_recovery_expectations_gf2(G_ex813)
    assert abs(enc_exps[4] - 7.0 / 3.0) < 1e-12
    assert abs(sum(enc_exps) - 5 * 2) < 1e-9  # Theorem 8.14: sum == n * k
    assert (e1 + e2) / 2.0 >= random_access_lower_bound(5, 2) - 1e-12

    # Example 8.20: k=4, (s1, s2)=(1, 3), n=8
    assert abs(file_dedicated_mds_expectation(8, 2, 1) - 4.0) < 1e-12
    assert abs(file_dedicated_mds_expectation(8, 6, 3) - 74.0 / 15.0) < 1e-12
    assert abs(systematic_global_mds_expectation(8, 4, 1) - 4.0) < 1e-12
    assert abs(systematic_global_mds_expectation(8, 4, 3) - 106.0 / 21.0) < 1e-12

    # Proposition 8.19 & Vlachos-Bar-Lev mixed-column bound on two_file_encoding
    G_ind, _ = build_file_generator_matrix([3, 3], [0.7, 0.3], 10, "individual", 0, 101)
    assert count_mixed_columns(G_ind, [3, 3]) == 0
    e_hot_ind = exact_target_recovery_expectation_gf2(G_ind, 0b000111)
    e_cold_ind = exact_target_recovery_expectation_gf2(G_ind, 0b111000)
    assert hyperbolic_bound_lhs([3, 3], [e_hot_ind, e_cold_ind]) <= 1.0 + 1e-9

    G_hyb1, _ = build_file_generator_matrix([3, 3], [0.7, 0.3], 10, "hybrid", 2, 101)
    assert count_mixed_columns(G_hyb1, [3, 3]) == 2 <= vbl_mixed_column_threshold(6)
    e_hot_h1 = exact_target_recovery_expectation_gf2(G_hyb1, 0b000111)
    e_cold_h1 = exact_target_recovery_expectation_gf2(G_hyb1, 0b111000)
    assert hyperbolic_bound_lhs([3, 3], [e_hot_h1, e_cold_h1]) <= 1.0 + 1e-9

    # Nonuniform CC exact check (eq. 8.28)
    assert abs(nonuniform_cc_expectation([0.5, 0.5]) - 3.0) < 1e-12

    # Cross-check jobs/two_file_encoding, multi_file_encoding, size_asymmetry_sweep
    two_job = _load_job("two_file_encoding")
    res_two = two_job.run(
        {
            "seed": "101",
            "s_hot": "3",
            "s_cold": "3",
            "n": "10",
            "p_hot": "0.7",
            "encoding_mode": "individual",
            "n_hot": "5",
            "shared_strands": "0",
            "trials": "1500",
        }
    )
    assert abs(res_two["e_hot"] - e_hot_ind) < 0.35
    assert abs(res_two["e_cold"] - e_cold_ind) < 0.35

    multi_job = _load_job("multi_file_encoding")
    G_m, _ = build_file_generator_matrix([2, 2, 2, 2], [0.65, 0.2, 0.1, 0.05], 12, "hybrid", 2, 201)
    tau_m = simulate_file_recovery(G_m, [2, 2, 2, 2], probs=[1.0 / 12.0] * 12, trials=200, seed=201)
    res_multi = multi_job.run(
        {
            "seed": "201",
            "f": "4",
            "file_sizes": "2|2|2|2",
            "lambdas": "0.65|0.20|0.10|0.05",
            "n": "12",
            "encoding_mode": "hybrid",
            "abundance_mode": "uniform",
            "abundance_alpha": "0.0",
            "shared_strands": "2",
            "trials": "200",
        }
    )
    for i in range(4):
        assert abs(res_multi["per_file_e"][i] - float(np.mean(tau_m[i]))) < 1e-7

    asym_job = _load_job("size_asymmetry_sweep")
    G_a, _ = build_file_generator_matrix([1, 5], [0.8, 0.2], 10, "size_proportional", 0, 401)
    tau_a = simulate_file_recovery(G_a, [1, 5], trials=200, seed=401)
    res_asym = asym_job.run(
        {
            "seed": "401",
            "f": "2",
            "file_sizes": "1|5",
            "lambdas": "0.8|0.2",
            "n": "10",
            "encoding_mode": "size_proportional",
            "shared_strands": "0",
            "trials": "200",
        }
    )
    assert abs(res_asym["per_file_e"][0] - float(np.mean(tau_a[0]))) < 1e-7
    assert abs(res_asym["per_file_e"][1] - float(np.mean(tau_a[1]))) < 1e-7


def main() -> int:
    verify_chapters_1_to_5()
    print("PASS: Chapters 1-5 (metrics, indel balls, bounds, VT codes)")
    verify_chapters_6_and_7()
    print("PASS: Chapters 6-7 (unordered sets, 1-bit CCC, sequence reconstruction)")
    verify_chapter_8_and_jobs()
    print("PASS: Chapter 8 & job cross-checks (coupon collector, recovery balance, hyperbolic bound)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
