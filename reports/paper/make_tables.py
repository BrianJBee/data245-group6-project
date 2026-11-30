"""Generate the LaTeX tables for the report from the CSVs in reports/tables and
reports/figures/*/model_comparison.csv, so every number in a table traces to a file.
Usage: python reports/paper/make_tables.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TAB, OUT = ROOT / "reports" / "tables", ROOT / "reports" / "paper" / "generated"
OUT.mkdir(exist_ok=True)
esc = lambda s: str(s).replace("$", r"\$").replace("&", r"\&").replace("%", r"\%")
SHORT = {"Adult 1994": "Adult 1994", "Adult 1994 (ACS-like features)": "Adult, ACS-like feat.", "ACS CA 2016": "CA 2016",
         "ACS CA 2017": "CA 2017", "ACS CA 2018": "CA 2018", "ACS TX 2018": "TX 2018", "ACS NY 2018": "NY 2018",
         "ACS CA 2018 @ $85K": r"CA 2018 @ \$85K"}
def write(name, header, rows, align):
    neg = lambda c: __import__("re").sub(r"(?<![\w$-])-(?=\d)", "$-$", c)   # typeset minus signs
    body = " \\\\\n".join(" & ".join(neg(c) for c in r) for r in rows)
    (OUT / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n")

# Table: datasets
o = pd.read_csv(TAB / "dataset_overview.csv")
write("tab_datasets", "Dataset & Rows & Feat. & $P(Y{=}1)$ & Male & Female & F/M",
      [[SHORT[r.Dataset], f"{r.Rows:,}", str(r.Features), f"{r['P(positive)']:.3f}", f"{r['P(pos | Male)']:.3f}",
        f"{r['P(pos | Female)']:.3f}", f"{r['Label ratio F/M (all rows)']:.2f}"] for _, r in o.iterrows()], "lrrrrrr")

# Table: five model families on the two baseline datasets
a = pd.read_csv(ROOT / "reports/figures/adult/model_comparison.csv").set_index("Model")
c = pd.read_csv(ROOT / "reports/figures/acs_income/model_comparison.csv").set_index("Model")
order = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "MLP (64-32)"]
write("tab_models", r"& \multicolumn{3}{c}{Adult 1994} & \multicolumn{3}{c}{ACS CA 2018} \\" + "\n" +
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\nModel & Acc. & F1 & AUC & Acc. & F1 & AUC",
      [[m.replace(" (64-32)", "")] + [f"{a.loc[m, k]:.3f}" for k in ("Accuracy", "F1", "ROC-AUC")] +
       [f"{c.loc[m, k]:.3f}" for k in ("Accuracy", "F1", "ROC-AUC")] for m in order], "lrrrrrr")

# Table: quality and sex gaps per dataset (logistic regression)
r = pd.read_csv(TAB / "state_year_comparison.csv")
ci = lambda row, k, f: f"{row[k]:{f}} [{row[k + ' lo']:{f}}, {row[k + ' hi']:{f}}]"
write("tab_gaps", r"Dataset & F1 & AUC & Label ratio & Pred.\ ratio & TPR gap & FPR gap",
      [[SHORT[x.Dataset], f"{x.F1:.3f}", f"{x['ROC-AUC']:.3f}", ci(x, "Label ratio", ".2f"), ci(x, "Pred ratio", ".2f"),
        ci(x, "TPR gap", "+.3f"), ci(x, "FPR gap", "+.3f")] for _, x in r.iterrows()], "lrrcccc")

# Table: transfer of the CA 2018 model (paired test-set bootstrap intervals from notebook 05)
t = pd.read_csv(TAB / "transfer_ca2018.csv")
ci2 = lambda x, k: f"{x[k]:+.3f} [{x[k + ' lo']:+.3f}, {x[k + ' hi']:+.3f}]"
write("tab_transfer", r"Target & Acc.\ own & $\Delta$ accuracy & $\Delta$ TPR gap & \multicolumn{2}{c}{Pred.\ rate} & Base \\" + "\n" +
      r"\cmidrule(lr){5-6}" + "\n& & (CA18 $-$ own) & (CA18 $-$ own) & own & CA18 &",
      [[SHORT[x.Target], f"{x['Acc own']:.3f}", ci2(x, "Acc change"), ci2(x, "TPR gap change"),
        f"{x['Pred rate own']:.3f}", f"{x['Pred rate CA18 model']:.3f}", f"{x['Base rate']:.3f}"] for _, x in t.iterrows()], "lrccrrr")

# Table: rows kept by each preparation step (notebook 06)
pc = pd.read_csv(TAB / "prep_counts.csv")
STEP = {"raw extract": "raw extract", "after dropping rows with a missing value": "drop rows with a missing value",
        "after dropping exact duplicates": "drop exact duplicates", "raw person file": "raw person file", "after ACSIncome filter": "ACSIncome filter"}
write("tab_prep", "Dataset & Step & Rows & Kept & Female",
      [[x.Dataset.replace("ACS ", ""), STEP[x.Step], f"{int(x.Rows):,}", "" if pd.isna(x["Kept vs previous"]) else f"{x['Kept vs previous']:.1%}".replace("%", r"\%"),
        "" if pd.isna(x["Share female"]) else f"{x['Share female']:.3f}"] for _, x in pc.iterrows() if x.Dataset in ("Adult", "ACS CA 2018")], "llrrr")

# Table: measured scaling (notebook 06)
sc = pd.read_csv(TAB / "scaling_times.csv"); sl = pd.read_csv(TAB / "scaling_slopes.csv").set_index("Model")
rows = []
for m, g in sc.groupby("Model", sort=False):
    g = g.set_index("Rows"); pr = sl.loc[m, "Predict s per 1,000 rows (150k model)"]
    rows.append([m.replace(" (150 trees)", "").replace(" (BIC, 10 variables)", ""), *[f"{g.loc[n, 'Fit s']:.2f}" for n in (10000, 50000, 150000)],
                 f"{sl.loc[m, 'Fit slope']:.2f}", "--" if pd.isna(pr) else f"{pr * 1000:.1f}"])
write("tab_scaling", r"& \multicolumn{3}{c}{Fit time (s) at $n$ rows} & Growth & Predict \\" + "\n" + r"\cmidrule(lr){2-4}" + "\nModel & 10k & 50k & 150k & rate & (ms/1k rows)", rows, "lrrrrr")

# Table: drift checks for deployment (notebook 06)
mo = pd.read_csv(TAB / "drift_monitor.csv")
write("tab_monitor", r"Snapshot & Max PSI (input) & Label ratio & $P(Y{=}1)$ & Unmapped & $\Delta$ acc.",
      [[x.Snapshot.replace("ACS ", ""), f"{x['Max PSI']:.3f} ({x['Feature with max PSI'].replace('Weekly Work Hours', 'Hours').replace('Class of Worker', 'Class')})",
        f"{x['Label ratio F/M']:.2f}", f"{x['P(positive)']:.3f}", f"{x['Unmapped occupation share (2018 table)']:.1%}".replace("%", r"\%"),
        "ref." if x.Snapshot == "ACS CA 2018" else f"{x['Acc change of CA18 model']:+.3f}"] for _, x in mo.iterrows()], "llrrrr")

# Table: 5-fold cross-validation (notebook 06)
cv = pd.read_csv(TAB / "cv_summary.csv"); single = pd.read_csv(TAB / "state_year_comparison.csv").set_index("Dataset")
ms = lambda x, k, f=".3f": f"{x[k + ' mean']:{f}} $\\pm$ {x[k + ' std']:.3f}"
write("tab_cv", "Dataset & F1 & TPR gap & Label ratio",
      sum([[[SHORT[x.Dataset] + ", 5-fold", ms(x, "F1"), ms(x, "TPR gap", "+.3f"), ms(x, "Label ratio")],
            [r"\quad single split", f"{single.loc[x.Dataset, 'F1']:.3f}", f"{single.loc[x.Dataset, 'TPR gap']:+.3f}", f"{single.loc[x.Dataset, 'Label ratio']:.3f}"]]
           for _, x in cv.iterrows()], []), "lccc")

# Table: education contrasts, count-based vs network-based
e = pd.read_csv(TAB / "education_contrasts.csv"); q = pd.read_csv(TAB / "causal_queries_by_snapshot.csv").set_index("Dataset")
rows = []
for name in ["Adult 1994", "ACS CA 2016", "ACS CA 2017", "ACS CA 2018", "ACS TX 2018", "ACS NY 2018"]:
    g = e[(e.Dataset == name) & (e.Contrast == "Graduate vs Bachelor's")].iloc[0]; b = e[(e.Dataset == name) & (e.Contrast == "Bachelor's vs HS")].iloc[0]
    k = name.replace("ACS ", "")
    net = [f"{q.loc[k, 'do(Edu) HC']:.3f}", f"{q.loc[k, 'do(Edu) Expert']:.3f}"] if k in q.index else ["--", "--"]
    rows.append([SHORT[name], f"{g.standardized:.3f} [{g.lo:.3f}, {g.hi:.3f}]", f"{b.standardized:.3f} [{b.lo:.3f}, {b.hi:.3f}]"] + net)
write("tab_education", r"& \multicolumn{2}{c}{Standardized from counts (ages 25+)} & \multicolumn{2}{c}{BA vs HS, networks} \\" + "\n" +
      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\nDataset & Graduate vs BA & BA vs HS & learned & augm.", rows, "lccrr")

# Table: learned graphs per snapshot
p = pd.read_csv(TAB / "causal_edge_persistence.csv"); ov = pd.read_csv(TAB / "causal_graph_overlap.csv").set_index("Dataset")
def eo(k):
    f = p[p.Edge == "Education -> Occupation"]; b = p[p.Edge == "Occupation -> Education"]
    return r"E $\to$ O" if len(f) and k in f.iloc[0].Datasets else r"O $\to$ E" if len(b) and k in b.iloc[0].Datasets else "none"
write("tab_graphs", r"Snapshot & Income parents (HC) & Edu/Occ & SHD & $J_{\mathrm{PC}}$",
      [[k, q.loc[k, "HC Income Parents"], eo(k), str(int(ov.loc[k, "HC SHD vs CA18"])), f"{ov.loc[k, 'PC skel Jaccard vs CA18']:.2f}"] for k in q.index], "lllrr")

# Table: counterfactual
cf = pd.read_csv(TAB / "counterfactual_graduate.csv").set_index("Quantity")["Value"]
lab = [("Her profile with a Bachelor's, income unknown", "Model P(>50K) for her profile with a Bachelor's"),
       ("Same job, education set to Graduate, income unknown", "Same job and hours, Education set to Graduate (no information about her income)"),
       ("Women 30--44, $do(\\text{Bachelor's})$, job responds", "Women 30-44, do(Bachelor's), job responds"),
       ("Women 30--44, $do(\\text{Graduate})$, job responds", "Women 30-44, do(Graduate), job responds"),
       ("Counterfactual given $Y{=}0$, job fixed", "COUNTERFACTUAL: she earns <=50K with a Bachelor's; had she a graduate degree, job fixed"),
       ("Counterfactual given $Y{=}0$, job responds", "COUNTERFACTUAL: same, occupation and hours respond")]
write("tab_counterfactual", "Quantity & $P(Y{=}1)$", [[a_, f"{cf[b_]:.3f}"] for a_, b_ in lab], "@{}p{0.76\\columnwidth}r@{}")
print("wrote", sorted(x.name for x in OUT.glob("*.tex")))
