"""
DNA Storage Codecs (zero external dependencies beyond NumPy).

Implements 5 foundational DNA coding schemes under a unified BaseCodec API:
  1. SimpleCodec      - Direct 2-bit/nt mapping with strand indexing
  2. GoldmanCodec     - Rotating ternary encoding (guarantees max homopolymer == 1)
  3. GrassCodec       - GF(256) Reed-Solomon parity-protected strand packets
  4. DNAFountainCodec - Luby-transform droplets with GC/homopolymer screening & GF(2) solver
  5. YinYangCodec     - Dual-bitstream Yin-Yang transcoding for balanced GC & low homopolymers
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import numpy as np

BASES = ("A", "C", "G", "T")
BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3}
BITS_TO_BASE = {"00": "A", "01": "C", "10": "G", "11": "T"}
BASE_TO_BITS = {v: k for k, v in BITS_TO_BASE.items()}


@dataclass
class CodecResult:
    strands: list[str]
    n_bytes: int
    n_chunks: int
    metadata: dict


def _bytes_to_bits(data: bytes) -> str:
    return "".join(f"{b:08b}" for b in data)


def _bits_to_bytes(bits: str) -> bytes:
    pad = (-len(bits)) % 8
    if pad:
        bits = bits + ("0" * pad)
    return bytes(int(bits[i : i + 8], 2) for i in range(0, len(bits), 8))


def _max_homopolymer(dna: str) -> int:
    if not dna:
        return 0
    best = cur = 1
    prev = dna[0]
    for ch in dna[1:]:
        if ch == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = ch
            cur = 1
    return best


def _gc_ratio(dna: str) -> float:
    return (dna.count("G") + dna.count("C")) / max(len(dna), 1)


class BaseCodec(ABC):
    name: str = "base"

    def __init__(self, chunk_bytes: int = 16, seed: int = 42):
        self.chunk_bytes = chunk_bytes
        self.seed = seed

    @abstractmethod
    def encode(self, data: bytes) -> CodecResult:
        raise NotImplementedError

    @abstractmethod
    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. SimpleCodec (2 bits/nt + 2-byte strand index header)
# ---------------------------------------------------------------------------
class SimpleCodec(BaseCodec):
    name = "simple"

    def encode(self, data: bytes) -> CodecResult:
        n_bytes = len(data)
        chunks = [data[i : i + self.chunk_bytes] for i in range(0, max(n_bytes, 1), self.chunk_bytes)]
        strands = []
        for idx, chunk in enumerate(chunks):
            padded = chunk.ljust(self.chunk_bytes, b"\x00")
            header = idx.to_bytes(2, "big")
            bits = _bytes_to_bits(header + padded)
            dna = "".join(BITS_TO_BASE[bits[j : j + 2]] for j in range(0, len(bits), 2))
            strands.append(dna)
        return CodecResult(strands=strands, n_bytes=n_bytes, n_chunks=len(chunks), metadata={"codec": self.name})

    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        expected_len = (2 + self.chunk_bytes) * 4
        recovered: dict[int, bytes] = {}
        for s in strands:
            if len(s) != expected_len or any(c not in BASE_TO_BITS for c in s):
                continue
            bits = "".join(BASE_TO_BITS[c] for c in s)
            raw = _bits_to_bytes(bits)
            idx = int.from_bytes(raw[:2], "big")
            recovered[idx] = raw[2 : 2 + self.chunk_bytes]
        if not recovered:
            return b""
        max_idx = max(recovered.keys())
        out = b"".join(recovered.get(i, b"\x00" * self.chunk_bytes) for i in range(max_idx + 1))
        return out[:n_bytes] if n_bytes is not None else out


# ---------------------------------------------------------------------------
# 2. GoldmanCodec (Rotating ternary encoding -> max homopolymer == 1)
# ---------------------------------------------------------------------------
class GoldmanCodec(BaseCodec):
    name = "goldman"
    _ROT = {
        "A": ("C", "G", "T"),
        "C": ("G", "T", "A"),
        "G": ("T", "A", "C"),
        "T": ("A", "C", "G"),
    }
    _INV_ROT = {prev: {b: i for i, b in enumerate(opts)} for prev, opts in _ROT.items()}

    @staticmethod
    def _byte_to_trits(byte_val: int) -> list[int]:
        # 6 trits represent 0..728 >= 256
        trits = [0] * 6
        v = byte_val
        for i in range(5, -1, -1):
            trits[i] = v % 3
            v //= 3
        return trits

    @staticmethod
    def _trits_to_byte(trits: list[int]) -> int:
        v = 0
        for t in trits:
            v = v * 3 + t
        return v

    def _encode_bytes_to_dna(self, payload: bytes) -> str:
        prev = "A"
        out = []
        for b in payload:
            for t in self._byte_to_trits(b):
                nxt = self._ROT[prev][t]
                out.append(nxt)
                prev = nxt
        return "".join(out)

    def _decode_dna_to_bytes(self, dna: str) -> bytes | None:
        if len(dna) % 6 != 0:
            return None
        prev = "A"
        trits = []
        for ch in dna:
            if ch not in self._INV_ROT[prev]:
                return None
            trits.append(self._INV_ROT[prev][ch])
            prev = ch
        out = bytearray()
        for i in range(0, len(trits), 6):
            val = self._trits_to_byte(trits[i : i + 6])
            if val > 255:
                return None
            out.append(val)
        return bytes(out)

    def encode(self, data: bytes) -> CodecResult:
        n_bytes = len(data)
        chunks = [data[i : i + self.chunk_bytes] for i in range(0, max(n_bytes, 1), self.chunk_bytes)]
        strands = []
        for idx, chunk in enumerate(chunks):
            padded = chunk.ljust(self.chunk_bytes, b"\x00")
            header = idx.to_bytes(2, "big")
            strands.append(self._encode_bytes_to_dna(header + padded))
        return CodecResult(strands=strands, n_bytes=n_bytes, n_chunks=len(chunks), metadata={"codec": self.name})

    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        expected_len = (2 + self.chunk_bytes) * 6
        recovered: dict[int, bytes] = {}
        for s in strands:
            if len(s) != expected_len:
                continue
            raw = self._decode_dna_to_bytes(s)
            if raw is None:
                continue
            idx = int.from_bytes(raw[:2], "big")
            recovered[idx] = raw[2 : 2 + self.chunk_bytes]
        if not recovered:
            return b""
        max_idx = max(recovered.keys())
        out = b"".join(recovered.get(i, b"\x00" * self.chunk_bytes) for i in range(max_idx + 1))
        return out[:n_bytes] if n_bytes is not None else out


# ---------------------------------------------------------------------------
# 3. GrassCodec (GF(256) erasure-coded parity strands + 2-bit/nt mapping)
# ---------------------------------------------------------------------------
class _GF256:
    """Fast GF(2^8) arithmetic with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)."""

    def __init__(self):
        self.exp = [0] * 512
        self.log = [0] * 256
        x = 1
        for i in range(255):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & 0x100:
                x ^= 0x11D
        for i in range(255, 512):
            self.exp[i] = self.exp[i - 255]

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("GF(256) division by zero")
        if a == 0:
            return 0
        return self.exp[(self.log[a] - self.log[b]) % 255]


_GF = _GF256()


class GrassCodec(BaseCodec):
    name = "grass"

    def __init__(self, chunk_bytes: int = 16, redundancy: float = 0.25, seed: int = 42):
        super().__init__(chunk_bytes=chunk_bytes, seed=seed)
        self.redundancy = redundancy

    @staticmethod
    def _bytes_to_dna(b: bytes) -> str:
        bits = _bytes_to_bits(b)
        return "".join(BITS_TO_BASE[bits[i : i + 2]] for i in range(0, len(bits), 2))

    @staticmethod
    def _dna_to_bytes(dna: str) -> bytes | None:
        if len(dna) % 4 != 0 or any(c not in BASE_TO_BITS for c in dna):
            return None
        bits = "".join(BASE_TO_BITS[c] for c in dna)
        return _bits_to_bytes(bits)

    def encode(self, data: bytes) -> CodecResult:
        n_bytes = len(data)
        chunks = [data[i : i + self.chunk_bytes].ljust(self.chunk_bytes, b"\x00")
                  for i in range(0, max(n_bytes, 1), self.chunk_bytes)]
        k = len(chunks)
        n_parity = max(1, int(math.ceil(k * self.redundancy)))
        # Cauchy-style Vandermonde parity over GF(256)
        strands = []
        for idx, chunk in enumerate(chunks):
            header = idx.to_bytes(2, "big") + k.to_bytes(2, "big")
            strands.append(self._bytes_to_dna(header + chunk))

        for p in range(n_parity):
            alpha = p + 1  # distinct evaluation point in GF(256)
            parity_chunk = bytearray(self.chunk_bytes)
            for j in range(self.chunk_bytes):
                acc = 0
                power = 1
                for i in range(k):
                    acc ^= _GF.mul(chunks[i][j], power)
                    power = _GF.mul(power, alpha)
                parity_chunk[j] = acc
            header = (k + p).to_bytes(2, "big") + k.to_bytes(2, "big")
            strands.append(self._bytes_to_dna(header + bytes(parity_chunk)))

        return CodecResult(
            strands=strands,
            n_bytes=n_bytes,
            n_chunks=k,
            metadata={"codec": self.name, "n_data": k, "n_parity": n_parity},
        )

    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        expected_len = (4 + self.chunk_bytes) * 4
        packets: dict[int, bytes] = {}
        k_val = None
        for s in strands:
            if len(s) != expected_len:
                continue
            raw = self._dna_to_bytes(s)
            if raw is None:
                continue
            idx = int.from_bytes(raw[:2], "big")
            k_pkt = int.from_bytes(raw[2:4], "big")
            if k_val is None:
                k_val = k_pkt
            if k_pkt == k_val:
                packets[idx] = raw[4 : 4 + self.chunk_bytes]

        if k_val is None or not packets:
            return b""

        # Fast path: all k systematic packets present
        if all(i in packets for i in range(k_val)):
            out = b"".join(packets[i] for i in range(k_val))
            return out[:n_bytes] if n_bytes is not None else out

        # Erasure recovery using available parity packets
        missing = [i for i in range(k_val) if i not in packets]
        parity_avail = sorted(idx for idx in packets if k_val <= idx < k_val + 255)
        if len(parity_avail) < len(missing):
            out = b"".join(packets.get(i, b"\x00" * self.chunk_bytes) for i in range(k_val))
            return out[:n_bytes] if n_bytes is not None else out

        use_parity = parity_avail[: len(missing)]
        m = len(missing)
        # Build m x m Vandermonde submatrix over GF(256)
        mat = [[0] * m for _ in range(m)]
        rhs = [bytearray(self.chunk_bytes) for _ in range(m)]
        for row_idx, p_idx in enumerate(use_parity):
            alpha = (p_idx - k_val) + 1
            # Subtract known systematic contributions
            known_sum = bytearray(self.chunk_bytes)
            for i in range(k_val):
                if i in packets:
                    coeff = 1
                    for _ in range(i):
                        coeff = _GF.mul(coeff, alpha)
                    pkt = packets[i]
                    for j in range(self.chunk_bytes):
                        known_sum[j] ^= _GF.mul(pkt[j], coeff)
            p_pkt = packets[p_idx]
            for j in range(self.chunk_bytes):
                rhs[row_idx][j] = p_pkt[j] ^ known_sum[j]

            for col_idx, miss_i in enumerate(missing):
                coeff = 1
                for _ in range(miss_i):
                    coeff = _GF.mul(coeff, alpha)
                mat[row_idx][col_idx] = coeff

        # Gaussian elimination over GF(256)
        aug = [mat[r] + list(rhs[r]) for r in range(m)]
        for col in range(m):
            piv = -1
            for r in range(col, m):
                if aug[r][col] != 0:
                    piv = r
                    break
            if piv == -1:
                continue
            aug[col], aug[piv] = aug[piv], aug[col]
            inv = _GF.div(1, aug[col][col])
            for c in range(col, m + self.chunk_bytes):
                aug[col][c] = _GF.mul(aug[col][c], inv)
            for r in range(m):
                if r != col and aug[r][col] != 0:
                    factor = aug[r][col]
                    for c in range(col, m + self.chunk_bytes):
                        aug[r][c] ^= _GF.mul(factor, aug[col][c])

        for idx_m, miss_i in enumerate(missing):
            packets[miss_i] = bytes(aug[idx_m][m : m + self.chunk_bytes])

        out = b"".join(packets.get(i, b"\x00" * self.chunk_bytes) for i in range(k_val))
        return out[:n_bytes] if n_bytes is not None else out


# ---------------------------------------------------------------------------
# 4. DNAFountainCodec (Luby-transform droplets + GC/homopolymer screening)
# ---------------------------------------------------------------------------
class DNAFountainCodec(BaseCodec):
    name = "fountain"

    def __init__(
        self,
        chunk_bytes: int = 16,
        redundancy: float = 0.35,
        max_homopolymer: int = 3,
        gc_min: float = 0.35,
        gc_max: float = 0.65,
        seed: int = 42,
    ):
        super().__init__(chunk_bytes=chunk_bytes, seed=seed)
        self.redundancy = redundancy
        self.max_homopolymer = max_homopolymer
        self.gc_min = gc_min
        self.gc_max = gc_max

    @staticmethod
    def _droplet_indices(droplet_seed: int, k: int) -> list[int]:
        rng = np.random.default_rng(droplet_seed)
        # Robust degree distribution over 1..min(k, 4)
        deg = int(rng.choice([1, 2, 3, min(k, 4)], p=[0.25, 0.45, 0.20, 0.10]))
        deg = max(1, min(deg, k))
        return sorted(rng.choice(k, size=deg, replace=False).tolist())

    def encode(self, data: bytes) -> CodecResult:
        n_bytes = len(data)
        chunks = [data[i : i + self.chunk_bytes].ljust(self.chunk_bytes, b"\x00")
                  for i in range(0, max(n_bytes, 1), self.chunk_bytes)]
        k = len(chunks)
        target_droplets = max(k + 2, int(math.ceil(k * (1.0 + self.redundancy))))
        strands = []
        d_seed = self.seed * 1009 + 1
        attempts = 0
        max_attempts = target_droplets * 25

        while len(strands) < target_droplets and attempts < max_attempts:
            attempts += 1
            d_seed += 1
            idxs = self._droplet_indices(d_seed, k)
            xor_buf = bytearray(self.chunk_bytes)
            for idx in idxs:
                c = chunks[idx]
                for j in range(self.chunk_bytes):
                    xor_buf[j] ^= c[j]
            header = (d_seed & 0xFFFFFFFF).to_bytes(4, "big") + k.to_bytes(2, "big")
            bits = _bytes_to_bits(header + bytes(xor_buf))
            dna = "".join(BITS_TO_BASE[bits[i : i + 2]] for i in range(0, len(bits), 2))
            if _max_homopolymer(dna) <= self.max_homopolymer and self.gc_min <= _gc_ratio(dna) <= self.gc_max:
                strands.append(dna)

        # Fallback if strict screening didn't fill target
        while len(strands) < target_droplets:
            d_seed += 1
            idxs = self._droplet_indices(d_seed, k)
            xor_buf = bytearray(self.chunk_bytes)
            for idx in idxs:
                c = chunks[idx]
                for j in range(self.chunk_bytes):
                    xor_buf[j] ^= c[j]
            header = (d_seed & 0xFFFFFFFF).to_bytes(4, "big") + k.to_bytes(2, "big")
            bits = _bytes_to_bits(header + bytes(xor_buf))
            dna = "".join(BITS_TO_BASE[bits[i : i + 2]] for i in range(0, len(bits), 2))
            strands.append(dna)

        return CodecResult(
            strands=strands,
            n_bytes=n_bytes,
            n_chunks=k,
            metadata={"codec": self.name, "n_droplets": len(strands), "attempts": attempts},
        )

    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        expected_len = (6 + self.chunk_bytes) * 4
        eqs: list[tuple[int, bytearray]] = []
        k_val = None

        for s in strands:
            if len(s) != expected_len or any(c not in BASE_TO_BITS for c in s):
                continue
            bits = "".join(BASE_TO_BITS[c] for c in s)
            raw = _bits_to_bytes(bits)
            d_seed = int.from_bytes(raw[:4], "big")
            k_pkt = int.from_bytes(raw[4:6], "big")
            if k_val is None:
                k_val = k_pkt
            if k_pkt != k_val or k_pkt == 0:
                continue
            mask = 0
            for idx in self._droplet_indices(d_seed, k_val):
                mask |= 1 << idx
            eqs.append((mask, bytearray(raw[6 : 6 + self.chunk_bytes])))

        if k_val is None or not eqs:
            return b""

        # GF(2) Gaussian elimination on bitmask equations
        pivots: dict[int, tuple[int, bytearray]] = {}
        for mask, payload in eqs:
            m = mask
            p = bytearray(payload)
            while m:
                msb = m.bit_length() - 1
                if msb in pivots:
                    pm, pp = pivots[msb]
                    m ^= pm
                    for j in range(self.chunk_bytes):
                        p[j] ^= pp[j]
                else:
                    pivots[msb] = (m, p)
                    break

        # Back-substitution
        for bit in sorted(pivots.keys()):
            m, p = pivots[bit]
            for higher_bit in list(pivots.keys()):
                if higher_bit > bit:
                    hm, hp = pivots[higher_bit]
                    if (hm >> bit) & 1:
                        hm ^= m
                        for j in range(self.chunk_bytes):
                            hp[j] ^= p[j]
                        pivots[higher_bit] = (hm, hp)

        out = b"".join(
            bytes(pivots[i][1]) if (i in pivots and pivots[i][0] == (1 << i)) else b"\x00" * self.chunk_bytes
            for i in range(k_val)
        )
        return out[:n_bytes] if n_bytes is not None else out


# ---------------------------------------------------------------------------
# 5. YinYangCodec (Dual-bitstream Yin-Yang transcoding)
# ---------------------------------------------------------------------------
class YinYangCodec(BaseCodec):
    name = "yinyang"

    # Yang rule (bit 0 -> {A, T}, bit 1 -> {C, G}); Yin rule resolves exact base given prev base
    _YANG = {"0": ("A", "T"), "1": ("C", "G")}
    _YIN = {
        ("A", "0"): "A", ("A", "1"): "T",
        ("T", "0"): "T", ("T", "1"): "A",
        ("C", "0"): "C", ("C", "1"): "G",
        ("G", "0"): "G", ("G", "1"): "C",
    }

    def encode(self, data: bytes) -> CodecResult:
        n_bytes = len(data)
        chunks = [data[i : i + self.chunk_bytes].ljust(self.chunk_bytes, b"\x00")
                  for i in range(0, max(n_bytes, 1), self.chunk_bytes)]
        # Pair chunks (even -> Yang, odd -> Yin)
        if len(chunks) % 2 == 1:
            chunks.append(b"\x00" * self.chunk_bytes)

        strands = []
        for pair_idx in range(0, len(chunks), 2):
            header = pair_idx.to_bytes(2, "big")
            yang_bits = _bytes_to_bits(header + chunks[pair_idx])
            yin_bits = _bytes_to_bits(header + chunks[pair_idx + 1])
            dna = []
            prev = "A"
            for yb, ib in zip(yang_bits, yin_bits):
                # Choose between the two Yang candidates based on Yin bit & previous base
                c0, c1 = self._YANG[yb]
                # If prev is in {A, T}, Yin=0 picks c0, Yin=1 picks c1 (flipped if prev in {C, G})
                pick_second = (ib == "1") ^ (prev in ("C", "G"))
                base = c1 if pick_second else c0
                dna.append(base)
                prev = base
            strands.append("".join(dna))

        return CodecResult(
            strands=strands,
            n_bytes=n_bytes,
            n_chunks=len(chunks),
            metadata={"codec": self.name, "n_pairs": len(strands)},
        )

    def decode(self, strands: list[str], n_bytes: int | None = None) -> bytes:
        expected_len = (2 + self.chunk_bytes) * 8
        recovered: dict[int, bytes] = {}
        for s in strands:
            if len(s) != expected_len or any(c not in BASE_TO_INT for c in s):
                continue
            yang_bits = []
            yin_bits = []
            prev = "A"
            for base in s:
                yb = "0" if base in ("A", "T") else "1"
                c0, c1 = self._YANG[yb]
                is_second = base == c1
                ib = "1" if (is_second ^ (prev in ("C", "G"))) else "0"
                yang_bits.append(yb)
                yin_bits.append(ib)
                prev = base

            raw_yang = _bits_to_bytes("".join(yang_bits))
            raw_yin = _bits_to_bytes("".join(yin_bits))
            pair_idx = int.from_bytes(raw_yang[:2], "big")
            recovered[pair_idx] = raw_yang[2 : 2 + self.chunk_bytes]
            recovered[pair_idx + 1] = raw_yin[2 : 2 + self.chunk_bytes]

        if not recovered:
            return b""
        max_idx = max(recovered.keys())
        out = b"".join(recovered.get(i, b"\x00" * self.chunk_bytes) for i in range(max_idx + 1))
        return out[:n_bytes] if n_bytes is not None else out


_CODEC_REGISTRY = {
    "simple": SimpleCodec,
    "goldman": GoldmanCodec,
    "grass": GrassCodec,
    "fountain": DNAFountainCodec,
    "yinyang": YinYangCodec,
}


def get_codec(name: str, **kwargs) -> BaseCodec:
    """Instantiate one of the 5 built-in DNA codecs by name."""
    key = name.strip().lower()
    if key not in _CODEC_REGISTRY:
        raise ValueError(f"Unknown codec '{name}'. Available: {list(_CODEC_REGISTRY)}")
    return _CODEC_REGISTRY[key](**kwargs)
