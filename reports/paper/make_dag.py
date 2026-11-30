"""Draw the CA 2018 constrained Hill-Climb DAG, styled by how many of the five
snapshots (CA 2016/2017/2018, TX 2018, NY 2018) contain each directed edge.
Reads reports/figures/causal/edges_hc_stability_*.json (written by notebook 04).
Usage: python reports/paper/make_dag.py   (needs Graphviz `dot` on PATH)
"""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures" / "causal"
snaps = {p.stem.split("_")[-1]: {(e["source"], e["target"]) for e in json.loads(p.read_text())["edges"]}
         for p in sorted(FIG.glob("edges_hc_stability_*.json"))}
assert len(snaps) == 5, sorted(snaps)
ref = snaps["ca2018"]
ROOTS = ["Sex", "Race", "Age", "Birthplace"]
lines = ['digraph G {', 'rankdir=LR; nodesep=0.28; ranksep=0.55; splines=true;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.10,0.05", fillcolor="#dbe9f6", color="#4d4d4d"];',
         'edge [fontname="Helvetica", fontsize=9, color="#333333", arrowsize=0.7];',
         '{rank=same; ' + "; ".join(ROOTS) + ';}']
for r in ROOTS: lines.append(f'{r} [fillcolor="#f6d6b8"];')
lines.append('Income [fillcolor="#cfe8c6"];')
for a, b in sorted(ref):
    n = sum((a, b) in s for s in snaps.values()); rev = sum((b, a) in s for s in snaps.values())
    style = 'penwidth=2.4' if n == 5 else 'penwidth=1.1' if n >= 3 else 'penwidth=1.1, style=dashed'
    if rev: style += ', color="#c0392b", fontcolor="#c0392b"'
    lines.append(f'{a} -> {b} [label="{n}/5{" (rev. " + str(rev) + ")" if rev else ""}", {style}];')
lines.append('}')
dot = "\n".join(lines)
for ext in ("pdf", "png"):
    subprocess.run(["dot", f"-T{ext}", "-Gdpi=200", "-o", str(FIG / f"dag_ca2018_stability.{ext}")], input=dot.encode(), check=True)
print("wrote", FIG / "dag_ca2018_stability.pdf")
