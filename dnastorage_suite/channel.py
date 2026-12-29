"""
Physical DNA channel simulator and biological constraint metrics.
"""

from dataclasses import dataclass
import numpy as np

BASES = ("A", "C", "G", "T")


def max_homopolymer(dna: str) -> int:
    """Return the longest contiguous run of identical bases in a DNA strand."""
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


def gc_content(dna: str) -> float:
    """Return fraction of G/C bases in [0, 1]."""
    if not dna:
        return 0.0
    return (dna.count("G") + dna.count("C")) / len(dna)


def bio_metrics(strands: list[str], payload_bits: int) -> dict:
    """Compute GC content, worst/mean homopolymer, total nt, and net density (bits/nt)."""
    if not strands:
        return {
            "n_strands": 0,
            "total_nt": 0,
            "mean_gc": 0.0,
            "max_homopolymer": 0,
            "net_density_bits_per_nt": 0.0,
        }
    total_nt = sum(len(s) for s in strands)
    gcs = [gc_content(s) for s in strands]
    runs = [max_homopolymer(s) for s in strands]
    return {
        "n_strands": len(strands),
        "total_nt": total_nt,
        "mean_gc": float(np.mean(gcs)),
        "max_homopolymer": int(max(runs)),
        "net_density_bits_per_nt": payload_bits / max(total_nt, 1),
    }


@dataclass
class ChannelStats:
    substitutions: int = 0
    insertions: int = 0
    deletions: int = 0
    dropped_strands: int = 0
    lost_strands: int = 0


class DNAChannel:
    """
    Simulates synthesis/storage/sequencing faults on a pool of DNA strands:
      - permanent_loss: strands permanently lost from the pool before sequencing
      - dropout_rate: per-read probability of uncorrectable sequencing dropout
      - sub_rate, ins_rate, del_rate: per-base substitution, insertion, deletion rates
    """

    def __init__(
        self,
        sub_rate: float = 0.0,
        ins_rate: float = 0.0,
        del_rate: float = 0.0,
        dropout_rate: float = 0.0,
        permanent_loss: int = 0,
        seed: int = 42,
    ):
        self.sub_rate = sub_rate
        self.ins_rate = ins_rate
        self.del_rate = del_rate
        self.dropout_rate = dropout_rate
        self.permanent_loss = permanent_loss
        self.rng = np.random.default_rng(seed)

    def mutate_strand(self, strand: str, stats: ChannelStats) -> str:
        if self.sub_rate == 0.0 and self.ins_rate == 0.0 and self.del_rate == 0.0:
            return strand
        out = []
        for b in strand:
            r = self.rng.random()
            if r < self.del_rate:
                stats.deletions += 1
                continue
            if r < self.del_rate + self.ins_rate:
                stats.insertions += 1
                out.append(BASES[int(self.rng.integers(0, 4))])
            if self.sub_rate > 0.0 and self.rng.random() < self.sub_rate:
                stats.substitutions += 1
                alts = [x for x in BASES if x != b]
                out.append(alts[int(self.rng.integers(0, 3))])
            else:
                out.append(b)
        return "".join(out)

    def transmit(self, strands: list[str]) -> tuple[list[str], ChannelStats]:
        """Apply permanent loss, dropout, and base-level errors to a list of strands."""
        stats = ChannelStats()
        n = len(strands)
        if n == 0:
            return [], stats

        keep_indices = list(range(n))
        if self.permanent_loss > 0:
            loss = min(self.permanent_loss, n)
            lost = set(self.rng.choice(n, size=loss, replace=False).tolist())
            keep_indices = [i for i in keep_indices if i not in lost]
            stats.lost_strands = loss

        received = []
        for idx in keep_indices:
            if self.dropout_rate > 0.0 and self.rng.random() < self.dropout_rate:
                stats.dropped_strands += 1
                continue
            received.append(self.mutate_strand(strands[idx], stats))
        return received, stats
