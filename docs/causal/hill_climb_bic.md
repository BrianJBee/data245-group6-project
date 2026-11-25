# Hill-Climb Search with BIC (score-based causal discovery)

Used in `notebooks/03_causal_discovery.ipynb` via **pgmpy** `HillClimbSearch(...).estimate(...)`.

| Setting | Value |
|---|---|
| Score | discrete BIC (`scoring_method='bic-d'`) |
| Max in-degree | 4 parents per node (`max_indegree=4`) |
| Moves | add, delete, reverse one edge |
| Data | 25,000-row ACS CA 2018 subsample (seed 245), 10 discretized variables |
| Output | a single DAG |

## 1. Idea

Greedy local search over DAGs $G$. Starting from the empty graph, at each step apply the single edge addition, deletion, or reversal that most increases the score while keeping the graph acyclic and within constraints. Stop when no move improves it.

$$
G^{(t+1)} = \arg\max_{G' \in \mathrm{Nbr}(G^{(t)})} \mathrm{Score}(G' ; D)
$$

## 2. BIC score

The score decomposes over nodes. For node $X_i$ with $r_i$ states, parent set $\mathrm{Pa}_i$ with $q_i = \prod_{Z \in \mathrm{Pa}_i} r_Z$ parent configurations, and counts $N_{ijk}$ (node in state $k$, parents in configuration $j$, $N_{ij} = \sum_k N_{ijk}$):

$$
\mathrm{BIC}(G; D) = \sum_{i=1}^{n} \left[ \sum_{j=1}^{q_i} \sum_{k=1}^{r_i} N_{ijk} \ln \frac{N_{ijk}}{N_{ij}} \;-\; \frac{\ln N}{2}\, q_i\,(r_i - 1) \right]
$$

The first term is the maximized log-likelihood $\ln P(D \mid \hat{\theta}, G)$. The second is the **parameter penalty**: each node pays $\tfrac{\ln N}{2}$ per free parameter, with $q_i (r_i - 1)$ free parameters in its conditional probability table.

With $N = 25{,}000$:

$$
\frac{\ln N}{2} = \frac{\ln 25000}{2} \approx 5.06 \ \text{log-likelihood units per parameter}.
$$

### Worked example: adding Sex as a parent of Income

Income ($r = 2$) already has parents Age (4), Occupation (6), Hours (4), so $q = 96$ and it has $96$ free parameters. Adding Sex (2 states) gives $q = 192$, adding $96$ parameters:

$$
\Delta\text{penalty} \approx 96 \times 5.06 \approx 486 .
$$

The edge is kept only if the log-likelihood gain exceeds this, which the direct Sex → Income effect did not, once Occupation and Hours were already parents.

## 3. Constraints

**In-degree cap:**

$$
|\mathrm{Pa}_i| \le 4 \quad \forall i .
$$

**Background knowledge (constrained run).** With roots $R = \{\text{Sex}, \text{Race}, \text{Age}, \text{Birthplace}\}$ and outcome $Y = \text{Income}$:

$$
\mathrm{Pa}(R_i) = \varnothing \ \ \forall R_i \in R,
\qquad
\mathrm{Ch}(Y) = \varnothing,
$$

equivalently the forbidden edge set

$$
F = \{\, V \rightarrow R_i \,\} \cup \{\, Y \rightarrow V \,\}, \qquad |F| = 41,
$$

passed to pgmpy as `ExpertKnowledge(forbidden_edges=...)`.

## 4. Why Hill-Climb came out sparse here

BIC's penalty grows with $\ln N$ times the size of the parent-configuration table, so each additional parent multiplies the cost. Constrained hill-climb kept 15 edges. Race ended up with none, and there is no direct Sex → Income or Education → Income edge. A lighter penalty (AIC, $\text{penalty} = q_i (r_i - 1)$) or a BDeu score would give a denser graph. The result is one DAG from the equivalence class, so reversible edges are not uniquely identified.
