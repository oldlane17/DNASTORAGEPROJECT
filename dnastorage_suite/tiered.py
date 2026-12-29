"""
Hot/Cold GF(2) Tiered DNA Storage Pooling.

Combines the project's hot/cold GF(2) mixing & demand-weighted strand abundance
with any of the 5 physical DNA codecs in `dnastorage_suite.codecs` and `DNAChannel`.
"""

from dataclasses import dataclass
import math
import numpy as np

from .channel import DNAChannel, bio_metrics
from .codecs import get_codec


@dataclass
class TieredResult:
    strategy: str
    hot_codec: str
    cold_codec: str
    n_strands: int
    total_nt: int
    mean_gc: float
    max_homopolymer: int
    net_density_bits_per_nt: float
    hot_recovered: bool
    cold_recovered: bool
    expected_reads_hot: float
    expected_reads_cold: float
    weighted_reads: float


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    n = max(len(a), len(b))
    pa = a.ljust(n, b"\x00")
    pb = b.ljust(n, b"\x00")
    return bytes(x ^ y for x, y in zip(pa, pb))


class TieredPool:
    """
    Encodes a hot file and a cold file into a unified DNA strand pool using
    one of three GF(2) pooling strategies:
      - 'individual': disjoint pools for hot and cold files
      - 'together':   joint XOR-mixed pool across hot + cold chunks
      - 'hybrid':     dedicated hot/cold strands + `shared_strands` XOR-mixed strands
    and transmits them through `DNAChannel` to measure recovery & bio metrics.
    """

    def __init__(
        self,
        hot_codec: str = "yinyang",
        cold_codec: str | None = None,
        chunk_bytes: int = 16,
        seed: int = 42,
    ):
        self.hot_codec_name = hot_codec
        self.cold_codec_name = cold_codec or hot_codec
        self.chunk_bytes = chunk_bytes
        self.seed = seed

    def run_experiment(
        self,
        hot_data: bytes,
        cold_data: bytes,
        strategy: str = "hybrid",
        p_hot: float = 0.8,
        shared_strands: int = 2,
        sub_rate: float = 0.0,
        ins_rate: float = 0.0,
        del_rate: float = 0.0,
        dropout_rate: float = 0.05,
        permanent_loss: int = 0,
    ) -> TieredResult:
        strategy = strategy.strip().lower()
        if strategy not in ("individual", "together", "hybrid"):
            raise ValueError(f"Unknown strategy '{strategy}'")

        hot_codec = get_codec(self.hot_codec_name, chunk_bytes=self.chunk_bytes, seed=self.seed)
        cold_codec = get_codec(self.cold_codec_name, chunk_bytes=self.chunk_bytes, seed=self.seed + 1)

        if strategy == "individual":
            res_hot = hot_codec.encode(hot_data)
            res_cold = cold_codec.encode(cold_data)
            all_strands = res_hot.strands + res_cold.strands
        elif strategy == "together":
            joint = hot_data + cold_data
            res_joint = hot_codec.encode(joint)
            res_hot = res_joint
            res_cold = res_joint
            all_strands = res_joint.strands
        else:  # hybrid: dedicated hot + cold + GF(2) XOR-mixed parity strands
            res_hot = hot_codec.encode(hot_data)
            res_cold = cold_codec.encode(cold_data)
            xor_payload = _xor_bytes(hot_data, cold_data)
            res_xor = hot_codec.encode(xor_payload)
            extra = res_xor.strands[: max(0, shared_strands)]
            all_strands = res_hot.strands + res_cold.strands + extra

        payload_bits = (len(hot_data) + len(cold_data)) * 8
        metrics = bio_metrics(all_strands, payload_bits)

        channel = DNAChannel(
            sub_rate=sub_rate,
            ins_rate=ins_rate,
            del_rate=del_rate,
            dropout_rate=dropout_rate,
            permanent_loss=permanent_loss,
            seed=self.seed + 7,
        )

        if strategy == "individual":
            rx_hot, _ = channel.transmit(res_hot.strands)
            rx_cold, _ = channel.transmit(res_cold.strands)
            dec_hot = hot_codec.decode(rx_hot, n_bytes=len(hot_data))
            dec_cold = cold_codec.decode(rx_cold, n_bytes=len(cold_data))
            hot_ok = dec_hot == hot_data
            cold_ok = dec_cold == cold_data
            n_h, n_c = len(res_hot.strands), len(res_cold.strands)
        elif strategy == "together":
            rx_all, _ = channel.transmit(all_strands)
            dec_joint = hot_codec.decode(rx_all, n_bytes=len(hot_data) + len(cold_data))
            hot_ok = dec_joint[: len(hot_data)] == hot_data
            cold_ok = dec_joint[len(hot_data) :] == cold_data
            n_h = n_c = len(all_strands)
        else:
            rx_hot, _ = channel.transmit(res_hot.strands)
            rx_cold, _ = channel.transmit(res_cold.strands)
            rx_xor, _ = channel.transmit(extra)
            dec_hot = hot_codec.decode(rx_hot, n_bytes=len(hot_data))
            dec_cold = cold_codec.decode(rx_cold, n_bytes=len(cold_data))
            # If one tier failed but the other + XOR parity survived, recover via GF(2)
            if dec_hot != hot_data and dec_cold == cold_data and rx_xor:
                dec_xor = hot_codec.decode(rx_xor, n_bytes=max(len(hot_data), len(cold_data)))
                cand_hot = _xor_bytes(dec_xor, cold_data)[: len(hot_data)]
                if cand_hot == hot_data:
                    dec_hot = cand_hot
            elif dec_cold != cold_data and dec_hot == hot_data and rx_xor:
                dec_xor = hot_codec.decode(rx_xor, n_bytes=max(len(hot_data), len(cold_data)))
                cand_cold = _xor_bytes(dec_xor, hot_data)[: len(cold_data)]
                if cand_cold == cold_data:
                    dec_cold = cand_cold
            hot_ok = dec_hot == hot_data
            cold_ok = dec_cold == cold_data
            n_h, n_c = len(res_hot.strands), len(res_cold.strands)

        # Coupon-collector expected reads scaled by dropout survival (1 - dropout_rate)
        surv = max(1.0 - dropout_rate, 1e-6)
        h_n = sum(1.0 / i for i in range(1, max(n_h, 1) + 1))
        c_n = sum(1.0 / i for i in range(1, max(n_c, 1) + 1))
        total_n = max(len(all_strands), 1)
        exp_hot = (total_n * h_n) / surv
        exp_cold = (total_n * c_n) / surv
        weighted = p_hot * exp_hot + (1.0 - p_hot) * exp_cold

        return TieredResult(
            strategy=strategy,
            hot_codec=self.hot_codec_name,
            cold_codec=self.cold_codec_name,
            n_strands=metrics["n_strands"],
            total_nt=metrics["total_nt"],
            mean_gc=metrics["mean_gc"],
            max_homopolymer=metrics["max_homopolymer"],
            net_density_bits_per_nt=metrics["net_density_bits_per_nt"],
            hot_recovered=hot_ok,
            cold_recovered=cold_ok,
            expected_reads_hot=exp_hot,
            expected_reads_cold=exp_cold,
            weighted_reads=weighted,
        )
