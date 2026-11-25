# PC Algorithm (constraint-based causal discovery)

Used in `notebooks/03_causal_discovery.ipynb` via **causal-learn** `pc(...)`.

| Setting | Value |
|---|---|
| CI test | G-squared (`indep_test='gsq'`) |
| Significance level | $\alpha = 0.01$ |
| Max conditioning set size | unlimited (default `depth = -1`) |
| Data | 25,000-row ACS CA 2018 subsample (seed 245), 10 discretized variables |
| Output | CPDAG (directed + undirected edges) |

## 1. Idea

PC starts from a complete undirected graph over the variables $V$ and deletes the edge $X - Y$ whenever it finds a set $S \subseteq V \setminus \{X, Y\}$ that makes $X$ and $Y$ conditionally independent. It grows $|S|$ from $0$ upward, using only current neighbors of $X$ or $Y$ as candidates for $S$.

## 2. Conditional-independence hypothesis

For each pair $(X, Y)$ and conditioning set $S$:

$$
H_0 : X \perp\!\!\!\perp Y \mid S
\qquad\text{i.e.}\qquad
P(X, Y \mid S) = P(X \mid S)\,P(Y \mid S)
$$

$$
H_1 : X \not\perp\!\!\!\perp Y \mid S
$$

The edge is **removed** if the test fails to reject $H_0$ (p-value $> \alpha$), and $S$ is stored as the separating set $\mathrm{Sepset}(X, Y)$.

## 3. G-squared test statistic

With $N_{xys}$ the observed count of $X=x, Y=y, S=s$ and the expected count under $H_0$

$$
E_{xys} = \frac{N_{x+s}\,N_{+ys}}{N_{++s}},
$$

the statistic is the likelihood-ratio statistic

$$
G^2 = 2 \sum_{s} \sum_{x} \sum_{y} N_{xys} \,\ln\!\left(\frac{N_{xys}}{E_{xys}}\right),
$$

which under $H_0$ is approximately $\chi^2$-distributed with

$$
\mathrm{df} = \big(r_{X} - 1\big)\big(r_{Y} - 1\big)\prod_{Z \in S} r_{Z} .
$$

Reject $H_0$ (keep the edge) when $p = P\!\left(\chi^2_{\mathrm{df}} \ge G^2\right) \le \alpha = 0.01$.

## 4. Orientation

1. **Colliders (v-structures):** for every unshielded triple $X - Z - Y$ (with $X$, $Y$ non-adjacent), orient $X \rightarrow Z \leftarrow Y$ iff $Z \notin \mathrm{Sepset}(X, Y)$.
2. **Meek rules:** propagate orientations that avoid new v-structures and cycles.
3. Edges that remain unoriented are not identifiable from observational data (Markov equivalence).

## 5. Background knowledge (constrained run)

Let $R = \{\text{Sex}, \text{Race}, \text{Age}, \text{Birthplace}\}$ be root variables and $Y = \text{Income}$ the outcome. The forbidden directed edges are

$$
F = \{\, V \rightarrow R_i : V \in \mathbf{V},\ R_i \in R \,\} \;\cup\; \{\, Y \rightarrow V : V \in \mathbf{V} \,\},
$$

so roots have no parents, $\mathrm{Pa}(R_i) = \varnothing$, and income has no children, $\mathrm{Ch}(Y) = \varnothing$. That is 41 forbidden directed edges in total.

## 6. Why PC came out dense here

The test has no complexity penalty. With $N = 25{,}000$, even small dependencies give $p \le 0.01$, so few edges are deleted. Constrained PC kept 32 directed and 5 undirected edges, including Sex → Income and Race → Income. To make it sparser, lower $\alpha$ (e.g. $10^{-4}$) or cap `depth`.
