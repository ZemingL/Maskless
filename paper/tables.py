"""Regenerate the full comparison table from paired, unrounded object data."""

from pathlib import Path

from comparison import comparison
from panel.panel import METHODS


def table():
    data = comparison()
    summary = data["validation"]
    reduced = data["excluding_pilot"]["metrics"]
    ids = {v: k for k, v in METHODS.items()}
    head = r"""\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}
\toprule
Method & \(\mathcal{J}\) & \(\mathcal{F}\) & \jf{} & 27 clips & Gap & 95\% interval\\
\midrule"""
    rows = [head]
    for name, v in sorted(
        summary["metrics"].items(), key=lambda t: t[1]["JF"], reverse=True
    ):
        if name in ids:
            label = (
                r"\href{https://davischallenge.org/json_data/raw_eval/2017/"
                + ids[name]
                + r"_davis.json}{"
                + name
                + "}"
            )
        else:
            label = r"\textbf{Maskless " + name.lower() + "}"
        row = [
            label,
            f"{v['J']:.2f}",
            f"{v['F']:.2f}",
            f"{v['JF']:.2f}",
            f"{reduced[name]['JF']:.2f}",
        ]
        if name == "Refined":
            row = [r"\bmark{" + c + "}" for c in row] + ["---", "---"]
        else:
            diff = summary["differences"][name]
            a, b = diff["cluster_bootstrap_95"]
            row.extend([rf"\({diff['delta']:+.2f}\)", rf"\([{a:+.2f},{b:+.2f}]\)"])
        rows.append(" & ".join(row) + r"\\")
    rows.extend([r"\bottomrule", r"\end{tabular*}"])
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    Path("paper/panel.tex").write_text(table())
