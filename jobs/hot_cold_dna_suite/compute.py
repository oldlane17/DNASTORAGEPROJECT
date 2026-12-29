"""
Volunteer-compute job: hot_cold_dna_suite

Self-contained benchmark combining all 5 DNA codecs (simple, goldman, grass,
fountain, yinyang) with hot/cold GF(2) pooling strategies (individual, together,
hybrid) under physical DNA channel faults (substitutions, indels, dropout,
permanent strand loss).

Conforms to SHARED_CODE/JOB_SPEC.md:
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O, only stdlib + numpy
  - Deterministic given params["seed"]
"""

import math
import numpy as np

BASES = ("A", "C", "G", "T")
BITS_TO_BASE = {"00": "A", "01": "C", "10": "G", "11": "T"}
BASE_TO_BITS = {v: k for k, v in BITS_TO_BASE.items()}


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _as_str(params: dict, key: str, default: str = "") -> str:
    val = params.get(key, default)
    return str(val).strip() if val != "" else default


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


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    n = max(len(a), len(b))
    pa = a.ljust(n, b"\x00")
    pb = b.ljust(n, b"\x00")
    return bytes(x ^ y for x, y in zip(pa, pb))


# --- GF(256) for Grass erasure coding ---
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    return 0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _gf_div(a: int, b: int) -> int:
    if a == 0:
        return 0
    return _GF_EXP[(_GF_LOG[a] - _GF_LOG[b]) % 255]


# --- 5 DNA Codecs ---
def _encode_simple(data: bytes, chunk_bytes: int) -> list[str]:
    chunks = [data[i : i + chunk_bytes].ljust(chunk_bytes, b"\x00")
              for i in range(0, max(len(data), 1), chunk_bytes)]
    out = []
    for idx, ch in enumerate(chunks):
        bits = _bytes_to_bits(idx.to_bytes(2, "big") + ch)
        out.append("".join(BITS_TO_BASE[bits[j : j + 2]] for j in range(0, len(bits), 2)))
    return out


def _decode_simple(strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    exp_len = (2 + chunk_bytes) * 4
    rec = {}
    for s in strands:
        if len(s) != exp_len or any(c not in BASE_TO_BITS for c in s):
            continue
        raw = _bits_to_bytes("".join(BASE_TO_BITS[c] for c in s))
        rec[int.from_bytes(raw[:2], "big")] = raw[2 : 2 + chunk_bytes]
    if not rec:
        return b""
    return b"".join(rec.get(i, b"\x00" * chunk_bytes) for i in range(max(rec) + 1))[:n_bytes]


_GOLDMAN_ROT = {"A": ("C", "G", "T"), "C": ("G", "T", "A"), "G": ("T", "A", "C"), "T": ("A", "C", "G")}
_GOLDMAN_INV = {p: {b: i for i, b in enumerate(opts)} for p, opts in _GOLDMAN_ROT.items()}


def _encode_goldman(data: bytes, chunk_bytes: int) -> list[str]:
    chunks = [data[i : i + chunk_bytes].ljust(chunk_bytes, b"\x00")
              for i in range(0, max(len(data), 1), chunk_bytes)]
    out = []
    for idx, ch in enumerate(chunks):
        prev = "A"
        dna = []
        for byte_val in idx.to_bytes(2, "big") + ch:
            v = byte_val
            trits = [0] * 6
            for t_i in range(5, -1, -1):
                trits[t_i] = v % 3
                v //= 3
            for t in trits:
                nxt = _GOLDMAN_ROT[prev][t]
                dna.append(nxt)
                prev = nxt
        out.append("".join(dna))
    return out


def _decode_goldman(strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    exp_len = (2 + chunk_bytes) * 6
    rec = {}
    for s in strands:
        if len(s) != exp_len:
            continue
        prev = "A"
        trits = []
        ok = True
        for c in s:
            if c not in _GOLDMAN_INV[prev]:
                ok = False
                break
            trits.append(_GOLDMAN_INV[prev][c])
            prev = c
        if not ok:
            continue
        raw = bytearray()
        for i in range(0, len(trits), 6):
            v = 0
            for t in trits[i : i + 6]:
                v = v * 3 + t
            if v > 255:
                ok = False
                break
            raw.append(v)
        if ok:
            rec[int.from_bytes(raw[:2], "big")] = bytes(raw[2 : 2 + chunk_bytes])
    if not rec:
        return b""
    return b"".join(rec.get(i, b"\x00" * chunk_bytes) for i in range(max(rec) + 1))[:n_bytes]


def _encode_grass(data: bytes, chunk_bytes: int, redundancy: float = 0.25) -> list[str]:
    chunks = [data[i : i + chunk_bytes].ljust(chunk_bytes, b"\x00")
              for i in range(0, max(len(data), 1), chunk_bytes)]
    k = len(chunks)
    n_par = max(1, int(math.ceil(k * redundancy)))
    out = []
    for idx, ch in enumerate(chunks):
        bits = _bytes_to_bits(idx.to_bytes(2, "big") + k.to_bytes(2, "big") + ch)
        out.append("".join(BITS_TO_BASE[bits[j : j + 2]] for j in range(0, len(bits), 2)))
    for p in range(n_par):
        alpha = p + 1
        par = bytearray(chunk_bytes)
        for j in range(chunk_bytes):
            acc = 0
            pw = 1
            for i in range(k):
                acc ^= _gf_mul(chunks[i][j], pw)
                pw = _gf_mul(pw, alpha)
            par[j] = acc
        bits = _bytes_to_bits((k + p).to_bytes(2, "big") + k.to_bytes(2, "big") + bytes(par))
        out.append("".join(BITS_TO_BASE[bits[j : j + 2]] for j in range(0, len(bits), 2)))
    return out


def _decode_grass(strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    exp_len = (4 + chunk_bytes) * 4
    pkts = {}
    k_val = None
    for s in strands:
        if len(s) != exp_len or any(c not in BASE_TO_BITS for c in s):
            continue
        raw = _bits_to_bytes("".join(BASE_TO_BITS[c] for c in s))
        idx = int.from_bytes(raw[:2], "big")
        kp = int.from_bytes(raw[2:4], "big")
        if k_val is None:
            k_val = kp
        if kp == k_val:
            pkts[idx] = raw[4 : 4 + chunk_bytes]
    if k_val is None or not pkts:
        return b""
    if all(i in pkts for i in range(k_val)):
        return b"".join(pkts[i] for i in range(k_val))[:n_bytes]
    missing = [i for i in range(k_val) if i not in pkts]
    par_avail = sorted(i for i in pkts if k_val <= i < k_val + 255)
    if len(par_avail) < len(missing):
        return b"".join(pkts.get(i, b"\x00" * chunk_bytes) for i in range(k_val))[:n_bytes]
    m = len(missing)
    aug = []
    for p_idx in par_avail[:m]:
        alpha = (p_idx - k_val) + 1
        row = []
        for miss_i in missing:
            coeff = 1
            for _ in range(miss_i):
                coeff = _gf_mul(coeff, alpha)
            row.append(coeff)
        known = bytearray(chunk_bytes)
        for i in range(k_val):
            if i in pkts:
                coeff = 1
                for _ in range(i):
                    coeff = _gf_mul(coeff, alpha)
                for j in range(chunk_bytes):
                    known[j] ^= _gf_mul(pkts[i][j], coeff)
        rhs = [pkts[p_idx][j] ^ known[j] for j in range(chunk_bytes)]
        aug.append(row + rhs)
    for col in range(m):
        piv = next((r for r in range(col, m) if aug[r][col] != 0), -1)
        if piv == -1:
            continue
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = _gf_div(1, aug[col][col])
        for c in range(col, m + chunk_bytes):
            aug[col][c] = _gf_mul(aug[col][c], inv)
        for r in range(m):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for c in range(col, m + chunk_bytes):
                    aug[r][c] ^= _gf_mul(fac, aug[col][c])
    for idx_m, miss_i in enumerate(missing):
        pkts[miss_i] = bytes(aug[idx_m][m : m + chunk_bytes])
    return b"".join(pkts.get(i, b"\x00" * chunk_bytes) for i in range(k_val))[:n_bytes]


def _droplet_idxs(d_seed: int, k: int) -> list[int]:
    rng = np.random.default_rng(d_seed)
    deg = int(rng.choice([1, 2, 3, min(k, 4)], p=[0.25, 0.45, 0.20, 0.10]))
    return sorted(rng.choice(k, size=max(1, min(deg, k)), replace=False).tolist())


def _encode_fountain(data: bytes, chunk_bytes: int, seed: int, redundancy: float = 0.35) -> list[str]:
    chunks = [data[i : i + chunk_bytes].ljust(chunk_bytes, b"\x00")
              for i in range(0, max(len(data), 1), chunk_bytes)]
    k = len(chunks)
    target = max(k + 2, int(math.ceil(k * (1.0 + redundancy))))
    strands = []
    d_seed = seed * 1009 + 1
    for _ in range(target * 25):
        if len(strands) >= target:
            break
        d_seed += 1
        xor_buf = bytearray(chunk_bytes)
        for idx in _droplet_idxs(d_seed, k):
            for j in range(chunk_bytes):
                xor_buf[j] ^= chunks[idx][j]
        bits = _bytes_to_bits((d_seed & 0xFFFFFFFF).to_bytes(4, "big") + k.to_bytes(2, "big") + bytes(xor_buf))
        dna = "".join(BITS_TO_BASE[bits[i : i + 2]] for i in range(0, len(bits), 2))
        if _max_homopolymer(dna) <= 3 and 0.35 <= _gc_ratio(dna) <= 0.65:
            strands.append(dna)
    while len(strands) < target:
        d_seed += 1
        xor_buf = bytearray(chunk_bytes)
        for idx in _droplet_idxs(d_seed, k):
            for j in range(chunk_bytes):
                xor_buf[j] ^= chunks[idx][j]
        bits = _bytes_to_bits((d_seed & 0xFFFFFFFF).to_bytes(4, "big") + k.to_bytes(2, "big") + bytes(xor_buf))
        strands.append("".join(BITS_TO_BASE[bits[i : i + 2]] for i in range(0, len(bits), 2)))
    return strands


def _decode_fountain(strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    exp_len = (6 + chunk_bytes) * 4
    pivots = {}
    k_val = None
    for s in strands:
        if len(s) != exp_len or any(c not in BASE_TO_BITS for c in s):
            continue
        raw = _bits_to_bytes("".join(BASE_TO_BITS[c] for c in s))
        d_seed = int.from_bytes(raw[:4], "big")
        kp = int.from_bytes(raw[4:6], "big")
        if k_val is None:
            k_val = kp
        if kp != k_val or kp == 0:
            continue
        m = 0
        for idx in _droplet_idxs(d_seed, k_val):
            m |= 1 << idx
        p = bytearray(raw[6 : 6 + chunk_bytes])
        while m:
            msb = m.bit_length() - 1
            if msb in pivots:
                pm, pp = pivots[msb]
                m ^= pm
                for j in range(chunk_bytes):
                    p[j] ^= pp[j]
            else:
                pivots[msb] = (m, p)
                break
    if k_val is None or not pivots:
        return b""
    for bit in sorted(pivots):
        m, p = pivots[bit]
        for hb in list(pivots):
            if hb > bit:
                hm, hp = pivots[hb]
                if (hm >> bit) & 1:
                    hm ^= m
                    for j in range(chunk_bytes):
                        hp[j] ^= p[j]
                    pivots[hb] = (hm, hp)
    return b"".join(
        bytes(pivots[i][1]) if (i in pivots and pivots[i][0] == (1 << i)) else b"\x00" * chunk_bytes
        for i in range(k_val)
    )[:n_bytes]


_YANG = {"0": ("A", "T"), "1": ("C", "G")}


def _encode_yinyang(data: bytes, chunk_bytes: int) -> list[str]:
    chunks = [data[i : i + chunk_bytes].ljust(chunk_bytes, b"\x00")
              for i in range(0, max(len(data), 1), chunk_bytes)]
    if len(chunks) % 2 == 1:
        chunks.append(b"\x00" * chunk_bytes)
    out = []
    for p_idx in range(0, len(chunks), 2):
        hdr = p_idx.to_bytes(2, "big")
        y_bits = _bytes_to_bits(hdr + chunks[p_idx])
        i_bits = _bytes_to_bits(hdr + chunks[p_idx + 1])
        prev = "A"
        dna = []
        for yb, ib in zip(y_bits, i_bits):
            c0, c1 = _YANG[yb]
            pick_second = (ib == "1") ^ (prev in ("C", "G"))
            base = c1 if pick_second else c0
            dna.append(base)
            prev = base
        out.append("".join(dna))
    return out


def _decode_yinyang(strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    exp_len = (2 + chunk_bytes) * 8
    rec = {}
    for s in strands:
        if len(s) != exp_len or any(c not in BASE_TO_BITS for c in s):
            continue
        y_bits, i_bits = [], []
        prev = "A"
        for base in s:
            yb = "0" if base in ("A", "T") else "1"
            c0, c1 = _YANG[yb]
            ib = "1" if ((base == c1) ^ (prev in ("C", "G"))) else "0"
            y_bits.append(yb)
            i_bits.append(ib)
            prev = base
        ry = _bits_to_bytes("".join(y_bits))
        ri = _bits_to_bytes("".join(i_bits))
        p_idx = int.from_bytes(ry[:2], "big")
        rec[p_idx] = ry[2 : 2 + chunk_bytes]
        rec[p_idx + 1] = ri[2 : 2 + chunk_bytes]
    if not rec:
        return b""
    return b"".join(rec.get(i, b"\x00" * chunk_bytes) for i in range(max(rec) + 1))[:n_bytes]


def _encode(codec: str, data: bytes, chunk_bytes: int, seed: int) -> list[str]:
    if codec == "simple":
        return _encode_simple(data, chunk_bytes)
    if codec == "goldman":
        return _encode_goldman(data, chunk_bytes)
    if codec == "grass":
        return _encode_grass(data, chunk_bytes)
    if codec == "fountain":
        return _encode_fountain(data, chunk_bytes, seed)
    if codec == "yinyang":
        return _encode_yinyang(data, chunk_bytes)
    raise ValueError(f"Unknown codec: {codec}")


def _decode(codec: str, strands: list[str], chunk_bytes: int, n_bytes: int) -> bytes:
    if codec == "simple":
        return _decode_simple(strands, chunk_bytes, n_bytes)
    if codec == "goldman":
        return _decode_goldman(strands, chunk_bytes, n_bytes)
    if codec == "grass":
        return _decode_grass(strands, chunk_bytes, n_bytes)
    if codec == "fountain":
        return _decode_fountain(strands, chunk_bytes, n_bytes)
    if codec == "yinyang":
        return _decode_yinyang(strands, chunk_bytes, n_bytes)
    raise ValueError(f"Unknown codec: {codec}")


def _transmit(strands: list[str], sub_rate: float, indel_rate: float, dropout_rate: float,
              permanent_loss: int, rng: np.random.Generator) -> list[str]:
    n = len(strands)
    if n == 0:
        return []
    keep = list(range(n))
    if permanent_loss > 0:
        loss = min(permanent_loss, n)
        lost = set(rng.choice(n, size=loss, replace=False).tolist())
        keep = [i for i in keep if i not in lost]
    out = []
    ins_rate = indel_rate * 0.5
    del_rate = indel_rate * 0.5
    for idx in keep:
        if dropout_rate > 0.0 and rng.random() < dropout_rate:
            continue
        s = strands[idx]
        if sub_rate == 0.0 and indel_rate == 0.0:
            out.append(s)
            continue
        buf = []
        for b in s:
            r = rng.random()
            if r < del_rate:
                continue
            if r < del_rate + ins_rate:
                buf.append(BASES[int(rng.integers(0, 4))])
            if sub_rate > 0.0 and rng.random() < sub_rate:
                alts = [x for x in BASES if x != b]
                buf.append(alts[int(rng.integers(0, 3))])
            else:
                buf.append(b)
        out.append("".join(buf))
    return out


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 101)
    codec = _as_str(params, "codec", "yinyang").lower()
    strategy = _as_str(params, "strategy", "hybrid").lower()
    hot_bytes_len = _as_int(params, "hot_bytes", 128)
    cold_bytes_len = _as_int(params, "cold_bytes", 128)
    chunk_bytes = _as_int(params, "chunk_bytes", 16)
    p_hot = _as_float(params, "p_hot", 0.8)
    shared_strands = _as_int(params, "shared_strands", 2)
    sub_rate = _as_float(params, "sub_rate", 0.0)
    indel_rate = _as_float(params, "indel_rate", 0.0)
    dropout_rate = _as_float(params, "dropout_rate", 0.05)
    permanent_loss = _as_int(params, "permanent_loss", 0)
    trials = _as_int(params, "trials", 10)

    rng = np.random.default_rng(seed)
    hot_data = rng.integers(0, 256, size=hot_bytes_len, dtype=np.uint8).tobytes()
    cold_data = rng.integers(0, 256, size=cold_bytes_len, dtype=np.uint8).tobytes()

    if strategy == "individual":
        s_hot = _encode(codec, hot_data, chunk_bytes, seed)
        s_cold = _encode(codec, cold_data, chunk_bytes, seed + 1)
        all_strands = s_hot + s_cold
        s_xor = []
    elif strategy == "together":
        all_strands = _encode(codec, hot_data + cold_data, chunk_bytes, seed)
        s_hot = s_cold = all_strands
        s_xor = []
    elif strategy == "hybrid":
        s_hot = _encode(codec, hot_data, chunk_bytes, seed)
        s_cold = _encode(codec, cold_data, chunk_bytes, seed + 1)
        s_xor = _encode(codec, _xor_bytes(hot_data, cold_data), chunk_bytes, seed + 2)[: max(0, shared_strands)]
        all_strands = s_hot + s_cold + s_xor
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    total_nt = sum(len(s) for s in all_strands)
    mean_gc = float(np.mean([_gc_ratio(s) for s in all_strands])) if all_strands else 0.0
    worst_hp = max((_max_homopolymer(s) for s in all_strands), default=0)
    payload_bits = (hot_bytes_len + cold_bytes_len) * 8
    net_density = payload_bits / max(total_nt, 1)

    hot_ok_cnt = 0
    cold_ok_cnt = 0
    for _ in range(trials):
        if strategy == "individual":
            dh = _decode(codec, _transmit(s_hot, sub_rate, indel_rate, dropout_rate, permanent_loss, rng), chunk_bytes, hot_bytes_len)
            dc = _decode(codec, _transmit(s_cold, sub_rate, indel_rate, dropout_rate, permanent_loss, rng), chunk_bytes, cold_bytes_len)
        elif strategy == "together":
            dj = _decode(codec, _transmit(all_strands, sub_rate, indel_rate, dropout_rate, permanent_loss, rng), chunk_bytes, hot_bytes_len + cold_bytes_len)
            dh, dc = dj[:hot_bytes_len], dj[hot_bytes_len:]
        else:
            dh = _decode(codec, _transmit(s_hot, sub_rate, indel_rate, dropout_rate, permanent_loss, rng), chunk_bytes, hot_bytes_len)
            dc = _decode(codec, _transmit(s_cold, sub_rate, indel_rate, dropout_rate, permanent_loss, rng), chunk_bytes, cold_bytes_len)
            rx_xor = _transmit(s_xor, sub_rate, indel_rate, dropout_rate, 0, rng)
            if dh != hot_data and dc == cold_data and rx_xor:
                dx = _decode(codec, rx_xor, chunk_bytes, max(hot_bytes_len, cold_bytes_len))
                cand = _xor_bytes(dx, cold_data)[:hot_bytes_len]
                if cand == hot_data:
                    dh = cand
            elif dc != cold_data and dh == hot_data and rx_xor:
                dx = _decode(codec, rx_xor, chunk_bytes, max(hot_bytes_len, cold_bytes_len))
                cand = _xor_bytes(dx, hot_data)[:cold_bytes_len]
                if cand == cold_data:
                    dc = cand
        if dh == hot_data:
            hot_ok_cnt += 1
        if dc == cold_data:
            cold_ok_cnt += 1

    surv = max(1.0 - dropout_rate, 1e-6)
    h_hot = sum(1.0 / i for i in range(1, max(len(s_hot), 1) + 1))
    h_cold = sum(1.0 / i for i in range(1, max(len(s_cold), 1) + 1))
    exp_hot = (max(len(all_strands), 1) * h_hot) / surv
    exp_cold = (max(len(all_strands), 1) * h_cold) / surv
    weighted_reads = p_hot * exp_hot + (1.0 - p_hot) * exp_cold

    return {
        "n_strands": int(len(all_strands)),
        "total_nt": int(total_nt),
        "net_density_bits_per_nt": round(net_density, 9),
        "mean_gc_content": round(mean_gc, 9),
        "max_homopolymer_worst": int(worst_hp),
        "hot_recovery_rate": round(hot_ok_cnt / trials, 9),
        "cold_recovery_rate": round(cold_ok_cnt / trials, 9),
        "expected_reads_hot": round(exp_hot, 9),
        "expected_reads_cold": round(exp_cold, 9),
        "weighted_expected_reads": round(weighted_reads, 9),
    }
