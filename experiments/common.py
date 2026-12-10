from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"; RES = ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "lines.linewidth": 1.2, "figure.dpi": 150, "savefig.bbox": "tight",
                     "font.family": "serif",
                     "font.serif": ["DejaVu Serif", "Liberation Serif", "Computer Modern Roman"],
                     "mathtext.fontset": "cm", "axes.unicode_minus": False})

def fmt(x, d=3):
    """Scientific notation for LaTeX tables."""
    if x == 0: return "0"
    s = f"{x:.{d}e}"; m, e = s.split("e")
    return f"${m}\\mathrm{{e}}{{{int(e)}}}$"

def write_table(name, header, rows, caption, label, align=None):
    align = align or "c" * len(header)
    lines = [r"\begin{table}[htbp]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             (r"\resizebox{\linewidth}{!}{" if len(header) >= 9 else "") + rf"\begin{{tabular}}{{{align}}}\toprule", " & ".join(header) + r"\\\midrule"]
    for r in rows:
        if r == "mid": lines.append(r"\midrule"); continue
        lines.append(" & ".join(str(c) for c in r) + r"\\")
    lines += [r"\bottomrule\end{tabular}" + ("}" if len(header) >= 9 else "") + r"\end{table}"]
    (RES / f"{name}.tex").write_text("\n".join(lines) + "\n")
