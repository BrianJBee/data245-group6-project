# Rubric checklist (working file, not part of the paper)

Maps each row of the DATA 245 rubric to where the paper answers it. The Excellent wording is quoted from the rubric.

| Rubric row | "Excellent" asks for | Where in `main.tex` | Evidence behind it |
|---|---|---|---|
| Problem Understanding and Formulation | very clear; practical applications **and** importance | Section I: The task; Why it matters in practice; Question | formal task statement; who uses the answer |
| Data Understanding and Exploration | detailed, comprehensive exploration; strong link to the problem | Section II.A–C, Table I, Fig. 1 | `reports/tables/eda_*.csv`, notebook 06 §2; baseline notebooks 02 |
| Data Preparation | detailed steps; strong reasons and evidence | Section III, Table II | `prep_counts.csv`, notebook 06 §1 |
| Modeling | comprehensive assumptions; correct modeling; in-depth analysis; modern tools; **complexity analysis** | Section IV.A–E (assumptions A1–A8), Table III | `scaling_times.csv`, `scaling_slopes.csv`, notebook 06 §4 |
| Evaluation | excellent evaluation; reflection on assumptions | Section V.A–J, Tables IV–IX, Figs. 2–4 | `state_year_comparison.csv`, `cv_*.csv`, `transfer_ca2018.csv`, `education_contrasts.csv` |
| Deployment | how to deploy for users; scalability and dynamic environment discussed deeply | Section VI, Table X | `drift_monitor.csv`, notebook 06 §5 |
| Discussions | excellent understanding of results in all problems | Section VII | ties exploration, comparison, transfer and causal study together |

## Unverified assumptions (replace when the Canvas spec is available)

- Deliverables for "Group Project Final Materials": assumed to be a paper plus slides. Not confirmed.
- Page limit: unknown. The paper is built in IEEE conference format.
- Whether a generative-AI disclosure is required: unknown. One is included in the Acknowledgments.
- Whether model tuning or cross-validation is graded: unknown. Cross-validation of the main model is included; no hyperparameter tuning was done.
- Department line in the author block: left as the course name and university only.
