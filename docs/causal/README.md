# Causal Discovery Extension (`scott/causal-discovery`)

Causal structure learning, Bayesian network inference, and cross-state/cross-year stability analysis on **Folktables ACSIncome** for the DATA 245 Group 6 project (`income > $50K` prediction and fairness audit). No neural networks are used.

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
| FCI constrained (25k, 10 vars, $\alpha=0.01$) | PAG | 37 | Flags possible latent confounding (`<->`, `o->`) on work/occupation edges |
| HC-BIC expanded (195,665 rows, 15 vars) | DAG | 39 dir | At full $N$, BIC retains `Education -> Income` alongside `Occupation -> Income` |

### 2. Cross-state & cross-year stability at $N = 25{,}000$ (`04_causal_stability.ipynb`)

| Snapshot | HC SHD vs CA18 | HC dir Jaccard vs CA18 | PC skel Jaccard vs CA18 | HC `Income` parents | `do(Edu)` ATE (HC / Expert) | Mean CDE (HC / Expert) | `Sex` TE (HC / Expert) |
|---|---:|---:|---:|---|---:|---:|---:|
| **CA 2018** | 0 | 1.000 | 1.000 | `Age, Hours, Occupation` | 0.2084 / 0.3454 | 0.0000 / 0.2166 | -0.0591 / -0.1424 |
| **CA 2017** | 7 | 0.611 | 0.973 | `Age, Education, Hours` | 0.3470 / 0.3503 | 0.3470 / 0.3503 | -0.0531 / -0.1323 |
| **CA 2016** | 5 | 0.706 | 1.000 | `Age, Education, Hours` | 0.3366 / 0.3421 | 0.3193 / 0.3269 | -0.0538 / -0.1376 |
| **TX 2018** | 4 | 0.765 | 0.921 | `Age, Hours, Occupation` | 0.1824 / 0.3402 | 0.0000 / 0.2395 | -0.0714 / -0.1808 |
| **NY 2018** | 9 | 0.526 | 0.947 | `Age, Education, Hours` | 0.3159 / 0.3241 | 0.2919 / 0.3036 | -0.0551 / -0.1440 |

* **Invariant core:** 8 of 15 HC edges appear in all 5/5 snapshots (`Age -> Education`, `Age -> Hours`, `Age -> Income`, `Age -> Marital`, `Education -> Occupation`, `Hours -> Income`, `Sex -> Hours`, `Sex -> Occupation`).
* **`Income` parent instability under BIC:** At $N = 25{,}000$, Hill-Climb flips `Income`'s third parent between `Occupation` (`CA 2018`, `TX 2018`) and `Education` (`CA 2017`, `CA 2016`, `NY 2018`), swinging the HC-derived Controlled Direct Effect `CDE(Education | Occupation)` from `0.0000` to `0.29–0.35`. Under the expert-augmented DAG (which includes both `Education -> Income` and `Sex -> Income`), `do(Education)` ATE is stable (`0.3241` to `0.3503`).
* **`Race` connectivity:** HC leaves `Race` isolated in 4/5 snapshots and connects it only in `NY 2018` (`Race -> Education`, `Race -> Marital`).
* **Fairness mediation (`Sex`):** Sparse HC never learns `Sex -> Income` in any snapshot, so `Sex TE (HC)` (`-0.0531` to `-0.0714`) reflects only indirect paths via `Hours` and `Occupation`—roughly half the raw sex gap (`-0.1112` to `-0.1575`) and half the expert-DAG total effect (`-0.1323` to `-0.1808`).

## Limitations

1. **Equivalence classes & non-uniqueness:** PC and GES return CPDAGs; Hill-Climb returns a single DAG from a Markov equivalence class, so reversible edge directions depend on search order unless fixed by background knowledge.
2. **Latent confounding:** Demographic/economic confounders not in ACSIncome (family background, within-state geography/cost of living, field of degree, labor-market discrimination) violate causal sufficiency. FCI flags potential confounding via bidirected edges but does not identify the confounder.
3. **Sample-size & discretization sensitivity:** At $N = 25{,}000$, PC ($\alpha = 0.01$) keeps nearly every edge while HC-BIC (`max_indegree=4`) prunes borderline `Income` parents. Coarse age, hours, and occupation bins also shift CI tests and CPT penalties.
4. **Background knowledge is an assumption:** Tier constraints (`Roots -> ... -> Income`) forbid reverse arrows by construction rather than learning them from data.
5. **Counterfactuals are illustrative only:** Unit-level (rung-3) counterfactuals—such as the worked example in `03_causal_discovery.ipynb` §10.4—are **not** identified by a Bayesian network fit to observational data alone. Computing them requires explicit, untestable structural equation and noise assumptions (logistic + Gumbel-max SCM in §10.4) and should be read as a methodological illustration, not an individual prediction.
