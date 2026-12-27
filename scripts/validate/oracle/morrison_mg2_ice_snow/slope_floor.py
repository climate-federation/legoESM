"""Synthetic MG2 argument-floor width comparison and production-deck inventory.

Run on a compute node with JAX_ENABLE_X64=1; this is a local switch probe,
not a climate skill or full-column oracle comparison. Outputs are stamped
with the source revision, dtype and synthetic concentration ratios.
"""
import argparse
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import _warm_rain as W
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
from legoesm.core.smooth import smooth_max
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy


def main():
    set_policy(PrecisionPolicy.fp64())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    out = parser.parse_args().output_dir
    out.mkdir(parents=True, exist_ok=True)
    ratios = np.array([0., .9, .975, 1., 1.025, 1.1, 2.])
    rows = {}
    for width in (.01, .1, .25):
        soft = W._mg2_slope_argument(jnp.array(ratios)*125., 500., width)/125.
        hard = np.maximum(ratios, 1.)
        rows[str(width)] = dict(argument_relative_gap=np.asarray(soft/hard-1).tolist(),
                               raw_slope_relative_gap=np.asarray((soft/hard)**(1/3)-1).tolist())
    rows['lse_0.1'] = dict(argument_relative_gap=np.asarray(
        smooth_max(jnp.array(ratios), jnp.ones(7), 10)/np.maximum(ratios, 1)-1).tolist())
    psd = {}
    from legoesm.atmosphere.physics.microphysics.morrison import resolve_morrison_flavor
    cfg = resolve_morrison_flavor(MorrisonConfig())
    for species in ('snow', 'ice'):
        lo = cfg.lams_min if species == 'snow' else 1000.
        shape = np.pi*(cfg.rho_snow if species == 'snow' else cfg.rho_cloud_ice)
        q = jnp.full(7, 1e-6)
        n = jnp.array(ratios)*(lo*.01)**3*1e-6/shape
        for wide in (False, True):
            outputs = []
            for width in (.1, 0.):
                if species == 'snow':
                    value = W.mg2_snow_slope(q, n, cfg._replace(mg2_slope_floor_rel_width=width),
                                             psd_sharpness=10. if wide else None)
                else:
                    value = W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, 5e-4,
                        log_width=1. if wide else cfg.mg2_ice_slope_log_width,
                        floor_rel_width=width)
                outputs.append(np.asarray(value))
            psd[f'{species}_outer_{"wide" if wide else "production"}'] = (outputs[0]/outputs[1]-1).tolist()
    data = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True)),
                module_path=str(Path(W.__file__).resolve()),
                source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(W.__file__), Path(__file__))},
                precision_policy={k: str(v) for k, v in get_policy()._asdict().items()},
                configuration=dict(floor_fraction=W._MG2_SLOPE_ARG_FLOOR_FRAC,
                    floor_width=cfg.mg2_slope_floor_rel_width,
                    ice_slope_log_width=cfg.mg2_ice_slope_log_width,
                    rho_snow=cfg.rho_snow, lams_min=cfg.lams_min, lams_max=cfg.lams_max),
                jax_version=jax.__version__, dtype=str(jnp.asarray(1.).dtype),
                synthetic=True, ratios=ratios.tolist(), widths=rows, psd_gaps=psd)
    (out/'slope_floor.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(data, indent=2), flush=True)
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    decks = []
    for deck in sorted(Path('config/amip').glob('amip_production*.yaml')):
        p = build_arg_parser()
        p.set_defaults(**load_yaml_config(deck, p))
        c = build_config_from_args(p.parse_args([]))
        decks.append(dict(deck=str(deck), microphysics=c.microphysics,
                          warm_rain_incloud=c.morrison_warm_rain_incloud,
                          cloud_scheme=c.cloud_scheme,
                          floor_width=c.morrison_mg2_slope_floor_rel_width))
    (out/'production_decks.json').write_text(json.dumps(decks, indent=2)+'\n')


if __name__ == '__main__':
    main()
