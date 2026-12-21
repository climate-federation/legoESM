"""Measure RULE 5 dewpoint gaps by point (synthetic) or by column (ICON input).

Run with the AES port's x64 CPU environment:
    python thermo_helper_gaps.py FIXTURE_DIR --write GAPS_JSON
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag

CASES = ("synthetic", "icon_input")
HARD = ag.IconAesGraupelConfig(**ag.ICON_AES_GRAUPEL_HARD_LIMIT)
DEFAULT = ag.IconAesGraupelConfig()
CONFIGS = {
    "phase": HARD._replace(temperature_width_K=DEFAULT.temperature_width_K),
    "min": HARD._replace(limiter_rel_width=DEFAULT.limiter_rel_width),
    "all_default": DEFAULT,
}


def gaps(z):
    args = tuple(jnp.asarray(z[f"in_{key}"]) for key in ("t", "qv", "p"))
    hard = np.asarray(ag.icon_aes_dewpoint_temperature(*args, config=HARD))
    result = {}
    for name, config in CONFIGS.items():
        soft = np.asarray(ag.icon_aes_dewpoint_temperature(*args, config=config))
        delta = np.abs(soft - hard)
        if not np.isfinite(delta).all():
            raise FloatingPointError(f"Non-finite dewpoint gap for {name}")
        result[name] = delta if delta.ndim == 1 else delta.max(axis=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("Set JAX_ENABLE_X64=1")

    records = {}
    for case in CASES:
        with np.load(args.fixture_dir / f"thermo_helpers_{case}.npz") as z:
            measures = gaps(z)
        records[case] = {name: gap.tolist() for name, gap in measures.items()}
        for name, gap in measures.items():
            print(f"RESULT {case} dewpoint {name}: max abs {gap.max():.12e} K")
    args.write.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
