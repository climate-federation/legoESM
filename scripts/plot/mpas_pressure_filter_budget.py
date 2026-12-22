"""Plot the real #2977 sample beside the synthetic #2832 census."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def render(production_path, synthetic_path, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prod = json.loads(Path(production_path).read_text())
    synthetic = json.loads(Path(synthetic_path).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for record in synthetic:
        rows = record['rows']
        color = '#E69F00' if record['form'] == 'legacy' else '#0072B2'
        axes[0].plot([r['scale'] for r in rows], [r['energy_W_m2'] for r in rows],
                     'o-', color=color, label=record['form'])
        axes[0].annotate(f"{rows[-1]['energy_W_m2']:.6g}",
                         (rows[-1]['scale'], rows[-1]['energy_W_m2']),
                         xytext=(-65, -18 if rows[-1]['energy_W_m2'] > 0 else 7),
                         textcoords='offset points')
    rows = prod['rows']
    axes[1].plot([r['scale'] for r in rows], [r['energy_W_m2'] for r in rows],
                 'o-', color='#0072B2', label='AS83, checkpoint, fixer off')
    axes[1].annotate(f"{rows[-1]['energy_W_m2']:.8g} W/m²",
                     (rows[-1]['scale'], rows[-1]['energy_W_m2']),
                     xytext=(-125, -20), textcoords='offset points')
    step = prod.get('step_scale1_minus_scale0')
    fixed = prod.get('energy_fixer_step')
    if step is not None:
        axes[1].text(.04, .80,
                     f"Paired {prod['dt_s']:g} s step, scale 1 minus 0\n"
                     f"ΔE, fixer off = {step['energy_J_m2']:.6g} J/m²\n"
                     + (f"ΔE, fixer on = {fixed['on']['scale1_minus_scale0_J_m2']:.2g} J/m²\n"
                        if fixed else '') +
                     f"Δwater = {step['water_kg_m2']:.3g} kg/m²\n"
                     f"Δdry air = {step['dry_air_kg_m2']:.3g} kg/m²",
                     transform=axes[1].transAxes, va='top', fontsize=9,
                     bbox=dict(facecolor='white', alpha=.9, edgecolor='0.8'))
    axes[0].set_title('Synthetic res3 / L10, seed 2832\nnu = 1e18 m⁴/s; n=3 scales per form')
    axes[1].set_title(f"Real checkpoint day {prod['checkpoint_day']:g}, res6 / L32\n"
                      f"nu = {prod['resolved_config']['nu_del4_ps']:.6g} m⁴/s; n=1 state")
    for ax in axes:
        ax.axhline(0, color='0.5', linewidth=.8)
        ax.set_xlabel('Surface-pressure diffusion scale')
        ax.set_ylabel('Signed energy work (W m$^{-2}$)')
        ax.set_xticks([0, .5, 1])
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('MPAS pressure-filter work, energy fixer off, fp64\n'
                 'Offline sample, not a climate drift estimate; different states and coefficients')
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', required=True)
    parser.add_argument('--synthetic', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    render(args.production, args.synthetic, args.output)
