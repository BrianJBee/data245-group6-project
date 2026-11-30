# Causal Discovery Extension (`scott/causal-discovery`)

Causal structure learning, Bayesian network inference, and cross-state/cross-year stability analysis on **Folktables ACSIncome** for the DATA 245 Group 6 project (`income > $50K` prediction and fairness audit). The causal analysis uses no neural networks (the predictive baseline in notebook 02 includes one MLP).

## What this branch adds

This work builds on the course textbook — [Kelleher, Mac Namee & D'Arcy 2015, *Fundamentals of Machine Learning for Predictive Data Analytics*, MIT Press](https://mitpress.mit.edu/9780262029445/), **Chapter 6 ("Probability-based Learning")**, specifically conditional independence and factorization (§6.2.3, p. 262) and Bayesian networks including d-separation (§6.4.4, p. 293, p. 300) — and extends it to structure learning and causal queries from the causal inference literature (Spirtes–Glymour–Scheines, Pearl, Zhang):

* **`notebooks/03_causal_discovery.ipynb`**: Structure learning on ACSIncome CA 2018 (25,000-row 10-variable sample + full 195,665-row 15-variable expansion + wage leakage sanity check) using **PC**, **Hill-Climb with discrete BIC**, **GES**, and **FCI** (latent confounders); background-knowledge tiers (`Sex`, `Race`, `Age`, `Birthplace` as roots with no parents; `Income` as sink with no children); topological DAG visualizations; 15-resample bootstrap; and rung-1/2/3 queries (`do(Education)`, backdoor adjustment, controlled direct effect holding `Occupation`, `Sex` mediation split, and one illustrative unit-level counterfactual).
* **`notebooks/04_causal_stability.ipynb`**: Cross-state (`CA 2018`, `TX 2018`, `NY 2018`) and cross-year (`CA 2017`, `CA 2016`) stability test at fixed $N = 25{,}000$ (seed `245`), comparing constrained PC and constrained Hill-Climb BIC graphs via Jaccard similarity, Structural Hamming Distance (SHD), `Income` parent sets, edge persistence, and downstream causal/fairness queries.
* **Algorithm notes**:
  * [`docs/causal/pc_algorithm.md`](pc_algorithm.md) — PC algorithm, $G^2$ conditional-independence tests, Meek orientation rules, and why PC stays dense at $N = 25{,}000, \alpha = 0.01$.
  * [`docs/causal/hill_climb_bic.md`](hill_climb_bic.md) — Greedy Hill-Climb search with `bic-d` and why $\tfrac{\ln N}{2} \approx 5.06$ per CPT parameter prunes borderline `Income` parents.
  * [`docs/causal/fci_algorithm.md`](fci_algorithm.md) — Fast Causal Inference (MAGs, PAGs, Possible-D-SEP, Zhang's rules R0–R10) for latent confounding.
* **Artifacts (`reports/figures/causal/`)**: Topological/circular DAG plots, cross-state stability figures (`stability_graph_overlap.png`, `stability_queries.png`), and exported edge lists (`edges_*.json`).

## How to run

Run from the repository root using a Python environment that has the project dependencies plus `pgmpy`, `causal-learn`, and `folktables` installed:

```bash
# 1. Verify ACS data loading (downloads PUMS files on first run into data/01_raw/acs/)
python -m src.datasets

# 2. Execute the cross-state / cross-year stability notebook (~45 seconds)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 04_causal_stability.ipynb

# 3. (Optional) Re-execute the full discovery notebook (~17 minutes, dominated by 15-var FCI)
jupyter nbconvert --to notebook --execute --inplace 03_causal_discovery.ipynb
```

## Key findings

### 1. Methods comparison on CA 2018 (`03_causal_discovery.ipynb`)

| Method / Run | Output | Edges | Key behavior |
|---|---|---:|---|
| PC constrained (25k, 10 vars, $G^2$, $\alpha=0.01$) | CPDAG | 32 dir + 5 und | Dense; keeps `Sex -> Income`, `Race -> Income`, `Education -> Income` |
| HC-BIC constrained (25k, 10 vars, `max_indegree=4`) | DAG | 15 dir | Sparse; `Income` parents = `Age, Hours, Occupation` (`Race` isolated) |
| GES unconstrained (25k, 10 vars, `bic-d`) | CPDAG | 16 dir + 5 und | Score-based over equivalence classes (no BK API in pgmpy) |
| FCI constrained (25k, 10 vars, $\alpha=0.01$) | PAG | 37 | Bidirected edges only among the middle variables; cannot flag confounding on root or `Income` edges (see Limitations 2) |
| HC-BIC expanded (195,665 rows, 15 vars) | DAG | 39 dir | At full $N$, BIC retains `Education -> Income` alongside `Occupation -> Income` |

### 2. Cross-state & cross-year stability at $N = 25{,}000$ (`04_causal_stability.ipynb`)

*Updated after the occupation-coding fix in `src/datasets.py`: earlier runs miscoded about 26% of CA 2016/2017 occupations. Tables are exported to `reports/tables/causal_*.csv`.*

| Snapshot | HC SHD vs CA18 | PC skel Jaccard vs CA18 | HC `Income` parents | Edu/Occ direction | BA-vs-HS `do(Edu)` (HC / Expert) | Raw `Sex` gap |
|---|---:|---:|---|---|---:|---:|
| **CA 2018** | 0 | 1.000 | `Age, Hours, Occupation` | `Education -> Occupation` | 0.2096 / 0.3455 | -0.1173 |
| **CA 2017** | 7 | 1.000 | `Age, Education, Hours` | `Occupation -> Education` | 0.3027 / 0.3096 | -0.1113 |
| **CA 2016** | 5 | 1.000 | `Age, Hours, Occupation` | `Occupation -> Education` | 0.0000 / 0.2129 | -0.1119 |
| **TX 2018** | 4 | 0.921 | `Age, Hours, Occupation` | `Education -> Occupation` | 0.1824 / 0.3401 | -0.1575 |
| **NY 2018** | 9 | 0.947 | `Age, Education, Hours` | `Education -> Occupation` | 0.3160 / 0.3241 | -0.1112 |

* **Edges in 5/5 snapshots (7):** `Age -> Hours`, `Age -> Income`, `Age -> Marital`, `Hours -> Income`, `Occupation -> Hours`, `Sex -> Hours`, `Sex -> Occupation`. This is agreement across five 25k samples at one seed; the bootstrap and the full-data run in notebook 03 show some of these are less stable.
* **`Income` parents and the Education/Occupation direction are not stable.** `Income`'s third parent is `Occupation` in three snapshots and `Education` in two, and the edge between `Education` and `Occupation` points each way in different snapshots (the background knowledge does not order them).
* **Do not read effect sizes off the networks.** The learned network gives a Bachelor's-vs-HS contrast between 0.00 and 0.32 and the expert-augmented network between 0.21 and 0.35, depending on edge choices the data do not determine. `05_state_year_comparison.ipynb` §4 estimates the same contrast from counts, standardized over demographics: 0.35 in every ACS snapshot.
* **`Sex`.** Under the assumption that `Sex` has no parents its total effect equals the raw gap. The HC networks return -0.03 to -0.07 because none contains `Sex -> Income`; that is misfit, not a smaller effect.
* **`Race`** is isolated in 4/5 HC graphs (connected only in `NY 2018`). This is a BIC-penalty artifact at 25k rows; PC keeps `Race -> Income` everywhere.

## Limitations

1. **Equivalence classes & non-uniqueness:** PC and GES return CPDAGs; Hill-Climb returns a single DAG from a Markov equivalence class, so reversible edge directions depend on search order unless fixed by background knowledge.
2. **Latent confounding:** Demographic/economic confounders not in ACSIncome (family background, within-state geography/cost of living, field of degree, labor-market discrimination) violate causal sufficiency. FCI can flag potential confounding via bidirected edges, but causal-learn applies background knowledge by fixing those edges as plain arrows, so in these runs it could not flag confounding on any edge from a root or into `Income`.
3. **Sample-size & discretization sensitivity:** At $N = 25{,}000$, PC ($\alpha = 0.01$) keeps nearly every edge while HC-BIC (`max_indegree=4`) prunes borderline `Income` parents. Coarse age, hours, and occupation bins also shift CI tests and CPT penalties.
4. **Background knowledge is an assumption:** Tier constraints (`Roots -> ... -> Income`) forbid reverse arrows by construction rather than learning them from data.
5. **Counterfactuals are illustrative only:** Unit-level (rung-3) counterfactuals—such as the worked example in `03_causal_discovery.ipynb` §10.4—are **not** identified by a Bayesian network fit to observational data alone. Computing them requires explicit, untestable structural equation and noise assumptions (logistic + Gumbel-max SCM in §10.4) and should be read as a methodological illustration, not an individual prediction.
