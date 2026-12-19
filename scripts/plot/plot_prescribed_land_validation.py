"""Plot actual pytest JUnit totals for prescribed-land boundary validation."""
from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


def junit_counts(path):
    """Return passed/failed/skipped counts; retain errors as failures."""
    cases = list(ET.parse(path).getroot().iter("testcase"))
    failed = sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
    skipped = sum(c.find("skipped") is not None for c in cases)
    return len(cases) - failed - skipped, failed, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [junit_counts(p) for p in (args.main, args.candidate)]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, idx, title, color in zip(axes, (0, 1), ("Passed", "Failed / errors"),
                                   ("#0072B2", "#D55E00")):
        values = [d[idx] for d in data]
        ax.bar(["origin/main", "Prescribed land"], values, color=color)
        for i, v in enumerate(values):
            ax.text(i, v, str(v), ha="center", va="bottom")
        ax.set(title=title, ylabel="Tests (count)", ylim=(0, max(values + [1]) * 1.15))
    fig.suptitle(f"CI ratchets — 2026-12-18; n={sum(data[0])}/{sum(data[1])} tests (main/candidate)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    return data


if __name__ == "__main__":
    main()
