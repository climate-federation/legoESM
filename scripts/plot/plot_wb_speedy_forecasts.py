"""Figures for the matched eight-start forecast diagnostic, failures included."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sha', required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from scripts.bench.wb_speedy_forecasts import FIELDS, LEADS, validate_pair
    data = json.loads(a.data.read_text())
    validate_pair(data['arms']['spectral_pe'], data['arms']['speedy'])
    lookup = {(r['dycore'], r['case'], r['lead']): r for r in data['records']}
    if len(lookup) != 48 or len(data['records']) != 48:
        raise ValueError('all 48 arm/date/lead rows must remain present')
    colors = {'spectral_pe': '#0072B2', 'speedy': '#D55E00'}  # Okabe-Ito
    names = {'spectral_pe': 'spectral PE', 'speedy': 'SPEEDY'}
    labels = {'t850': 'T850 [K]', 'z500': 'Z500 [m]', 'u850': 'U850 [m/s]',
              'q700': 'q700 [kg/kg]', 'ps': 'ps [Pa]'}
    dates = data['protocol']['dates']
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = f'instrument {a.sha[:10]} | {datetime.now(timezone.utc).date()} | n=8 requested starts/arm'
    model = data['protocol']['model_sha'][:10]

    def save(fig, filename, title):
        fig.suptitle(f'{stamp}\n{title} | model {model}', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(a.out/filename, dpi=160, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(5, 3, figsize=(15, 15), sharex=True)
    for r, field in enumerate(FIELDS):
        for c, lead in enumerate(LEADS):
            ax = axes[r, c]
            for arm, offset, marker, level in [('spectral_pe', -.06, 'o', .96), ('speedy', .06, '^', .88)]:
                values = []
                for i in range(8):
                    row = lookup[arm, i, lead]
                    score = (row.get('scores') or {}).get(field)
                    values.append(np.nan if score is None else score['rmse'])
                    if score is None:
                        # A missing score is a categorical mark, never y=0.
                        ax.text(i+offset, level, '×', color=colors[arm], ha='center',
                                transform=ax.get_xaxis_transform())
                ax.plot(np.arange(8)+offset, values, marker=marker, markersize=4,
                        linewidth=.8, color=colors[arm], label=names[arm])
            ax.set_ylabel('RMSE '+labels[field], fontsize=8)
            if r == 0:
                ax.set_title(f'{lead} h', fontsize=10)
            ax.grid(alpha=.2)
            if r == 4:
                ax.set_xticks(range(8), [d[5:10] for d in dates], rotation=30)
                ax.set_xlabel('ERA5 start date in 2020 (month-day)', fontsize=8)
            ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=8)
    save(fig, 'forecast_rmse_by_date.png', 'Area-weighted untrained RMSE; × = unscored/failed (no imputation)')

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, field in zip(axes.flat, FIELDS):
        for arm, offset, marker, level in [('spectral_pe', -.025, 'o', .96), ('speedy', .025, '^', .88)]:
            values = []
            for j, lead in enumerate(LEADS):
                row = data['aggregate'][arm][str(lead)]['by_field'][field]
                values.append(np.nan if row['mean_rmse'] is None else row['mean_rmse'])
                if row['mean_rmse'] is None:
                    ax.text(j+offset, level, f"{row['n_finite']}/8", color=colors[arm],
                            ha='center', transform=ax.get_xaxis_transform())
            ax.plot(np.arange(3)+offset, values, marker=marker, color=colors[arm], label=names[arm])
        ax.set_xticks(range(3), ['6 h', '24 h', '5 days'])
        ax.set_ylabel('Mean RMSE '+labels[field])
        ax.grid(alpha=.2)
    axes.flat[5].axis('off')
    axes.flat[0].legend(fontsize=8)
    save(fig, 'forecast_mean_rmse.png', 'Mean of eight per-date RMSEs only; missing means show finite count/8')

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.axis('off')
    cell, shade, row_labels = [], [], []
    for arm in ('spectral_pe', 'speedy'):
        for i, date in enumerate(dates):
            text, color = [], []
            row_labels.append(f'{names[arm]} {date}')
            for lead in LEADS:
                row = lookup[arm, i, lead]
                status = row['status']
                short = {'FINITE': 'FINITE', 'BLOW_UP': 'BLOW-UP', 'EXECUTION_FAILURE': 'EXEC ERR',
                         'DIAGNOSTIC_FAILURE': 'DIAG ERR', 'INPUT_MUTATION': 'INPUT MUT',
                         'NO_VALID_CELLS': 'NO CELLS'}.get(status, status)
                fill = '#009E73' if status == 'FINITE' else '#D55E00'
                if row.get('native_feasibility') is False:
                    short += '\nnative FAIL'
                    if status == 'FINITE':
                        fill = '#E69F00'
                text.append(short); color.append(fill)
            cell.append(text); shade.append(color)
    table = ax.table(cellText=cell, cellColours=shade, rowLabels=row_labels,
                     colLabels=['6 h', '24 h', '120 h'], loc='center', colWidths=[.2]*3)
    table.auto_set_font_size(False); table.set_fontsize(8); table.scale(1, 2.)
    save(fig, 'untrained_forecast_status.png', 'Forward endpoint full-carry status; native feasibility is a separate strict gate')

    fig, axes = plt.subplots(1, 5, figsize=(16, 4), sharey=True)
    for ax, field in zip(axes, FIELDS):
        for arm, marker in [('spectral_pe', 'o'), ('speedy', '^')]:
            values = [(lookup[arm, i, lead].get('scorable_area_fraction') or {}).get(field, np.nan)
                      for lead in LEADS for i in range(8)]
            ax.plot(range(24), values, marker=marker, markersize=3, linewidth=.7,
                    color=colors[arm], label=names[arm])
        ax.set_xticks([3.5, 11.5, 19.5], ['6 h', '24 h', '120 h'])
        ax.set_ylim(0, 1.02); ax.set_title(labels[field], fontsize=9); ax.grid(alpha=.2)
    axes[0].set_ylabel('Scorable cosine-area fraction [1]')
    axes[0].legend(fontsize=7)
    save(fig, 'forecast_scoring_support.png', 'Common support when both arms are finite; otherwise standalone support')
    (a.out/'forecast_figures.json').write_text(json.dumps(dict(
        input_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
        plot_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), instrument_sha=a.sha,
        rows=len(lookup), dates=dates), indent=2))
    print('WB_SPEEDY_FORECAST_FIGURES_COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    main()
