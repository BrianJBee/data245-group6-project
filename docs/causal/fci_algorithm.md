# FCI: Fast Causal Inference (constraint-based discovery with latent confounders)

**Status:** FCI is run in `notebooks/03_causal_discovery.ipynb` (§5.1 on 25k rows, §9.4 on full data). This section documents the method and its settings, which mirror the PC run, via **causal-learn** `fci(...)`.

| Setting | Planned value |
|---|---|
| CI test | G-squared (`independence_test_method='gsq'`), inherited from PC |
| Significance level | $\alpha = 0.01$ (same as PC, for comparability) |
| Max conditioning set size | unlimited (`depth = -1`) |
| Data | same 25,000-row ACS CA 2018 subsample (seed 245), 10 discretized variables |
| Output | PAG (partial ancestral graph) |

## 1. Why FCI

PC assumes **causal sufficiency**: no unmeasured variable $L$ causes two measured variables. In the ACS data that is implausible (family background, region within CA, immigration cohort, and discrimination itself are unmeasured). When a latent $L$ exists with $X \leftarrow L \rightarrow Y$, PC can return a spurious $X \rightarrow Y$. FCI drops causal sufficiency and reports which edges might be confounded instead of forcing a direction.

## 2. Representation: MAGs and PAGs

A **maximal ancestral graph (MAG)** $M$ over the observed variables $\mathbf{V}$ marginalizes out the latents $\mathbf{L}$. Edge marks encode ancestry, not direct causation:

$$
X \rightarrow Y \;\Longleftrightarrow\; X \in \mathrm{An}(Y) \ \text{and}\ Y \notin \mathrm{An}(X)
$$

$$
X \leftrightarrow Y \;\Longleftrightarrow\; X \notin \mathrm{An}(Y) \ \text{and}\ Y \notin \mathrm{An}(X)
\quad(\text{a latent common cause})
$$

The MAG preserves the independence model: for disjoint $X, Y, S \subseteq \mathbf{V}$,

$$
X \perp_{m} Y \mid S \ \text{in}\ M
\;\Longleftrightarrow\;
X \perp_{d} Y \mid S \ \text{in the full DAG over}\ \mathbf{V} \cup \mathbf{L}.
$$

A **PAG** $P$ represents the whole Markov equivalence class $[M]$. Each edge end carries one of three marks:

| Mark | Meaning |
|---|---|
| tail $-$ | the same tail in every MAG of the class |
| arrowhead $>$ | the same arrowhead in every MAG of the class |
| circle $\circ$ | varies across the class (undetermined) |

So $X \circ\!\!\rightarrow Y$ means "$Y$ is not an ancestor of $X$, but $X$ may cause $Y$ or they may share a latent cause."

## 3. Conditional-independence testing (inherited from PC)

Same hypothesis and statistic as PC:

$$
H_0 : X \perp\!\!\!\perp Y \mid S,
\qquad
G^2 = 2 \sum_{s}\sum_{x}\sum_{y} N_{xys} \ln\!\left(\frac{N_{xys}}{E_{xys}}\right),
\qquad
E_{xys} = \frac{N_{x+s}\,N_{+ys}}{N_{++s}},
$$

$$
G^2 \overset{H_0}{\sim} \chi^2_{\mathrm{df}},
\qquad
\mathrm{df} = \big(r_{X}-1\big)\big(r_{Y}-1\big)\prod_{Z \in S}r_{Z},
$$

and the edge is removed when $p > \alpha$, storing $\mathrm{Sepset}(X, Y) = S$.

## 4. The algorithm

1. **Skeleton (PC stage):** start complete with $\circ\!-\!\circ$ edges; delete edges using CI tests over adjacency-based sets, as in PC.
2. **R0, initial colliders:** for each unshielded triple $X \ast\!-\!\ast Z \ast\!-\!\ast Y$, orient $X \ast\!\!\rightarrow Z \leftarrow\!\!\ast Y$ iff $Z \notin \mathrm{Sepset}(X, Y)$. ($\ast$ is a wildcard mark.)
3. **Possible-D-SEP stage (new in FCI):** with latents, a separating set may need non-adjacent variables. For each remaining edge $X - Y$, test again with $S \subseteq \mathrm{PossDSep}(X) \setminus \{X, Y\}$, where $\mathrm{PossDSep}(X)$ collects nodes reachable along paths whose interior nodes are colliders or lie in triangles. Delete newly separated edges, reset all marks to $\circ$, and redo R0.
4. **Orientation rules** (Zhang 2008, R1–R10), applied until nothing changes.

### Arrowhead propagation and additional v-structure rules

- **R1:** if $\alpha \ast\!\!\rightarrow \beta \;\circ\!\!-\!\!\ast\; \gamma$ with $\alpha, \gamma$ non-adjacent, orient $\beta \rightarrow \gamma$. (No new collider at $\beta$.)
- **R2:** if $\alpha \rightarrow \beta \ast\!\!\rightarrow \gamma$ or $\alpha \ast\!\!\rightarrow \beta \rightarrow \gamma$, and $\alpha \ast\!\!-\!\!\circ\, \gamma$, orient $\alpha \ast\!\!\rightarrow \gamma$. (Avoids directed and almost-directed cycles.)
- **R3:** if $\alpha \ast\!\!\rightarrow \beta \leftarrow\!\!\ast \gamma$, $\alpha \ast\!\!-\!\!\circ\, \theta \,\circ\!\!-\!\!\ast \gamma$, $\alpha, \gamma$ non-adjacent, and $\theta \ast\!\!-\!\!\circ\, \beta$, orient $\theta \ast\!\!\rightarrow \beta$.

### Discriminating path rule

- **R4:** a path $u = \langle \theta, \ldots, \alpha, \beta, \gamma \rangle$ is **discriminating for $\beta$** if $\theta$ and $\gamma$ are non-adjacent, and every node strictly between $\theta$ and $\beta$ is a collider on $u$ and a parent of $\gamma$. If $\beta \circ\!\!-\!\!\ast \gamma$:

$$
\beta \in \mathrm{Sepset}(\theta, \gamma) \;\Rightarrow\; \beta \rightarrow \gamma,
\qquad
\beta \notin \mathrm{Sepset}(\theta, \gamma) \;\Rightarrow\; \alpha \leftrightarrow \beta \leftrightarrow \gamma .
$$

This is how FCI orients a collider that is shielded (hidden inside a triangle) and so invisible to R0.

### Tail rules (completeness)

- **R5–R7:** orient tails on undirected and uncovered circle paths (relevant with selection bias).
- **R8–R10:** turn $\alpha \circ\!\!\rightarrow \gamma$ into $\alpha \rightarrow \gamma$ when an (uncovered potentially) directed path from $\alpha$ to $\gamma$ already exists.

With R1–R10 the output PAG is **complete**: every circle left is genuinely undetermined.

## 5. How FCI differs from PC when confounders are present

| | PC | FCI |
|---|---|---|
| Assumption | causal sufficiency (no latents) | latents and selection allowed |
| Separating sets | adjacents only | adjacents **plus** $\mathrm{PossDSep}$ |
| Output | CPDAG: $\rightarrow$, $-$ | PAG: $\rightarrow$, $\leftrightarrow$, $\circ\!\!\rightarrow$, $\circ\!\!-\!\!\circ$ |
| $X \leftarrow L \rightarrow Y$ | may report spurious $X \rightarrow Y$ | reports $X \leftrightarrow Y$ or $X \circ\!\!\rightarrow Y$ |
| Meaning of $X \rightarrow Y$ | direct cause | $X$ is an ancestor of $Y$, and no latent confounds them |

**Expected effect here:** some PC edges, such as Education $\rightarrow$ Income or Sex $\rightarrow$ Occupation, may become $\circ\!\!\rightarrow$ or $\leftrightarrow$. That is a warning that the interventional numbers from the BN could be confounded, not proof that they are. Extra Possible-D-SEP tests can also delete edges PC kept.

## 6. Background knowledge (same constraints as PC and hill-climb)

With roots $R = \{\text{Sex}, \text{Race}, \text{Age}, \text{Birthplace}\}$ and outcome $Y = \text{Income}$, the forbidden directed edges are

$$
F = \{\, V \rightarrow R_i : V \in \mathbf{V},\ R_i \in R \,\} \;\cup\; \{\, Y \rightarrow V : V \in \mathbf{V} \,\},
\qquad |F| = 41 .
$$

In ancestral-graph terms these become **mark** constraints. No observed variable is an ancestor of a root, and Income is an ancestor of nothing:

$$
V \notin \mathrm{An}(R_i) \;\Rightarrow\; \text{mark at } V \text{ on } V \ast\!-\!\ast R_i \text{ is an arrowhead: } R_i \rightarrow V \ \text{or}\ R_i \leftrightarrow V,
$$

$$
Y \notin \mathrm{An}(V) \;\Rightarrow\; \text{mark at } V \text{ on } V \ast\!-\!\ast Y \text{ is an arrowhead: } V \rightarrow Y \ \text{or}\ V \leftrightarrow Y .
$$

In theory FCI would still allow $\text{Sex} \leftrightarrow V$: background knowledge rules out reverse causation, not confounding. **In practice causal-learn does not do this.** Its `fci_orient_bk` step replaces every edge covered by a forbidden rule with a plain directed edge (tail and arrowhead) before the orientation rules run, so in our runs every edge from a root and every edge into Income is `-->` by construction. The PAGs in notebook 03 therefore cannot show possible confounding on those edges; only the edges among the middle variables carry information about latent confounders.

## 7. Caveats

- FCI needs more and larger CI tests (Possible-D-SEP), so it is slower than PC and more sensitive to sparse cells after discretization.
- With $N = 25{,}000$ and $\alpha = 0.01$ it will likely stay dense, like PC.
- Bidirected edges flag possible confounding. They do not identify the confounder.
