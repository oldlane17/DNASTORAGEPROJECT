"""
dnastorage_suite — Self-contained DNA Digital Data Storage Suite.

Provides:
  - 5 DNA codecs (SimpleCodec, GoldmanCodec, GrassCodec, DNAFountainCodec, YinYangCodec)
  - Hot/Cold GF(2) tiered pooling & strand-abundance strategies
  - Physical DNA channel simulation (substitutions, indels, dropout, strand loss)
  - Biological constraint & information-density metrics
"""

from .codecs import (
    BaseCodec,
    CodecResult,
    DNAFountainCodec,
    GoldmanCodec,
    GrassCodec,
    SimpleCodec,
    YinYangCodec,
    get_codec,
)
from .channel import ChannelStats, DNAChannel, bio_metrics
from .tiered import TieredPool, TieredResult

__all__ = [
    "BaseCodec",
    "CodecResult",
    "SimpleCodec",
    "GoldmanCodec",
    "GrassCodec",
    "DNAFountainCodec",
    "YinYangCodec",
    "get_codec",
    "DNAChannel",
    "ChannelStats",
    "bio_metrics",
    "TieredPool",
    "TieredResult",
]
