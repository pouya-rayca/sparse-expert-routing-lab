# Assignment objectives and independent verification

## The constraint that couples tokens

For token $t$, expert $e$, and temperature $T$, compute normalized probabilities $p_{te}=\mathrm{softmax}(z_t/T)_e$. Each token has an ordered shortlist $S_t$ of width $w$. Let $x_{te}$ be one when the assignment accepts this pair. Feasible assignments satisfy

$$
\sum_e x_{te} \leq k,\qquad \sum_t x_{te}\leq C_e,\qquad
x_{te}\in\{0,1\},\qquad x_{te}=0\quad (e\notin S_t).
$$

The uniform budget is the ceiling of capacity factor times requested slots divided by expert count, capped at the token count. Explicit capacities can disable an expert. Slots belong to experts and cannot be transferred between them. The binary constraint prevents duplicate routes to the same expert.

## Five rules

| Rule | Who moves first | Decisions that can change |
| --- | --- | --- |
| `fifo` | Tokens in input order | None. Only each token’s first k candidates are visited |
| `priority` | Proposals among the first k, highest probability first | None |
| `fallback` | All shortlisted proposals by probability | None. A token stops at k acceptances |
| `deferred` | Tokens offer to experts in rank order | An expert can replace its weakest retained offer |
| `optimal` | Global residual network | A new augmenting path can undo multiple choices |

The deferred rule values each offer by the probability difference between this candidate and the next shortlisted option. For the last option, the outside value is zero. This is a fixed priority score. It does not adapt to the availability of the next option and is not the marginal gain in a global objective. A min-heap at each expert tracks its weakest accepted offer. Every candidate edge can be proposed at most once, so displacement chains terminate.

For logits tied within a token, smaller expert IDs rank first. For equal proposal scores, earlier tokens and smaller expert IDs win. Flow sends paths in deterministic heap order for a fixed input. Multiple optimal edge sets can share one objective value.

## Why rematching changes the result

Take two tokens with k = 1 and shortlist width two. Token A ranks experts 0 and 1. Token B ranks 0 and 2. Each of the first two experts has one slot, and expert 2 is unavailable. Suppose A has the highest probability on expert 0.

```mermaid
flowchart LR
    A["A"] -->|"first choice"| X["Expert 0, one slot"]
    A -->|"backup"| Y["Expert 1, one slot"]
    B["B"] -->|"first choice"| X
    B -->|"backup"| Z["Expert 2, disabled"]
```

Greedy fallback takes A → 0, leaving B unserved. A residual path from B to 0 can undo A → 0 and redirect A to 1. Both tokens now have a route. The Go test `TestRematchingBeatsGreedy` fixes these exact constraints.

## Flow algorithm

Build a source-to-token arc with capacity k, a token-to-expert arc of capacity one with cost $1-p_{te}$, and an expert-to-sink arc with capacity $C_e$. The reverse arc begins with zero capacity and negated cost. Send a unit of flow along the shortest residual path until the sink is unreachable.

An augmenting path always contains a unit-capacity token-to-expert arc. At termination the assignment has maximum cardinality. At fixed cardinality $F$, the total cost is $F-\sum_{te}p_{te}x_{te}$, so minimizing cost maximizes retained probability mass. No token-fairness term is present. A token can receive zero slots while another receives k.

The first shortest-path search sees nonnegative costs. Later searches use reduced costs $c_{uv}+h_u-h_v$ and update each reachable vertex potential by its distance. This preserves nonnegative reduced costs on reachable residual arcs in exact arithmetic. The implementation clamps small negative roundoff to zero and rejects reduced costs below −10⁻⁹.

For $V$ vertices, $A$ directed residual arcs and $F$ accepted slots, the heap-based search takes approximately $O(F A\log V)$ operations and $O(A+V)$ storage. The Go oracle enforces a small-batch work limit. Skip `optimal` when exploring large traces.

## Independent checks

The SciPy verifier builds an incidence matrix on all token-expert pairs. Noncandidate edges have upper bound zero. Stage one maximizes total assignment. Stage two fixes its optimal value and maximizes mass. Bipartite flow integrality allows the linear relaxation to attain an integral optimum. Compare counts and mass instead of raw edge IDs because ties can select different optima.

With 64 random trials and seed 83, the local Go and SciPy runs agreed on every slot count. The largest absolute mean mass discrepancy was below 10⁻¹⁵. A separate exhaustive Go search checks tiny graphs without relying on relaxation or reduced costs.

These checks establish agreement for the sampled graphs. They cannot establish that the chosen objective aligns with a downstream model’s loss.
