"""EXAMPLE – delete before launch.

Deterministic toy computation for end-to-end testing of the volunteer compute pipeline.
"""

import random
import time


def _as_int(params: dict, key: str) -> int:
    return int(params[key])


def _as_float(params: dict, key: str) -> float:
    return float(params[key])


def run(params: dict) -> dict:
    seed = _as_int(params, "seed")
    steps = _as_int(params, "steps")
    drift = _as_float(params, "drift")

    # Pacing so the example job reliably clears min_seconds=1 on any CPU.
    time.sleep(1.2)

    rng = random.Random(seed)
    value = 0.0
    curve = []
    timestamps = []
    up_count = 0

    for i in range(steps):
        delta = drift + rng.uniform(-1.0, 1.0)
        if delta >= 0:
            up_count += 1
        value += delta
        curve.append(round(value, 9))
        timestamps.append(i)

    p_up = round(up_count / steps, 9)
    p_down = round(1.0 - p_up, 9)

    return {
        "score": round(value, 9),
        "n_trades": steps,
        "p_up": p_up,
        "p_down": p_down,
        "curve": curve,
        "timestamps": timestamps,
    }
