# Sparse expert routing under capacity pressure

**Six experts. Forty-eight tokens. Ninety-six requested routes.** At a capacity factor of one the arithmetic balances perfectly. On a shifted synthetic batch, arrival-order routing still discards 21.9% of the requested slots on average. A global optimizer fills every slot, yet a simpler fallback rule reaches the designated expert slightly more often.

This repository separates three decisions that are easy to conflate when debugging a mixture-of-experts layer. A learned gate ranks experts. A dispatcher decides which ranked choices fit. A placement policy determines where the activation travels. Each decision has its own objective and its own control experiment.

| If your question concerns… | Start here | Check against |
|---|---|---|
| An empty route despite spare capacity | [Four-token example](#four-tokens-in-six-slots) | [Residual flow](routing/flow.go) |
| The meaning of an optimal assignment | [Objective and counterexample](#where-greedy-gets-stuck) | [Independent solver](experiments/oracle.py) |
| The effect of gate regularization | [Training study](#from-a-learned-gate-to-a-hard-assignment) | [Full sweep](examples/summary.md) |
| Traffic that moves between racks | [Placement experiment](#a-second-experiment-moves-the-inputs) | [Traffic reconstruction](topology/fabric.py) |

## Four tokens in six slots

Run the dispatcher by itself with Go 1.22 or later. Each input line carries a complete request. The reference stream contains an overload and an outage.

```sh
mkdir -p bin runs
go build -o bin/routebench ./cmd/routebench
bin/routebench < examples/requests.jsonl > runs/routes.jsonl
```

The first line of [the input stream](examples/requests.jsonl) is small enough to solve on paper.

```json
{
  "id": "overload",
  "logits": [[4,3,0], [4,0,1], [4,0,1], [4,2,0]],
  "k": 1,
  "factor": 1,
  "policies": ["fifo", "priority", "fallback", "deferred", "optimal"]
}
```

The formatted object above is for reading. The executable expects the entire object on one line. There are four tokens, each asking for one expert. Uniform allocation rounds the four requested slots divided among three experts up to two per expert. The resulting capacity vector is `[2,2,2]`.

Every row ranks expert 0 first. FIFO takes the first two tokens. Priority notices something that the first column alone hides. Tokens 1 and 2 have weaker alternatives than token 0. Their normalized probabilities for expert 0 are higher, so they win the two contested slots.

```mermaid
flowchart LR
    subgraph Tokens
        A["0 · 4, 3, 0"]
        B["1 · 4, 0, 1"]
        C["2 · 4, 0, 1"]
        D["3 · 4, 2, 0"]
    end
    subgraph Experts
        X["0 · full"]
        Y["1 · full"]
        Z["2 · empty"]
    end
    A -->|fallback| Y
    B --> X
    C --> X
    D -->|fallback| Y
```

The diagram shows the fallback result. Expert 2 stays empty because every token has already reached its requested fanout. That is a valid outcome even though one third of the allocated slots go unused.

| Policy | Token 0 | Token 1 | Token 2 | Token 3 | Accepted | Mean mass |
|---|---:|---:|---:|---:|---:|---:|
| FIFO | 0 | 0 | — | — | 2 | 0.414410 |
| Priority | — | 0 | 0 | — | 2 | 0.468120 |
| Fallback | 1 | 0 | 0 | 1 | 4 | 0.563794 |
| Deferred | 1 | 0 | 0 | 1 | 4 | 0.563794 |
| Optimal | 1 | 0 | 0 | 1 | 4 | 0.563794 |

Mass is the sum of accepted gate probabilities divided by the token count. A token without an expert contributes zero. The [JSON Lines contract](docs/protocol.md) specifies how empty routes, capacity overrides and zero denominators are represented.

## Where greedy gets stuck

Now remove a choice. Give token A scores `[6,2,0]` and token B scores `[3,0,2]`. Restrict each shortlist to its first two experts, request one assignment per token and set capacities to `[1,1,0]`.

A has a stronger claim on expert 0 by probability. B has a stronger claim by necessity. Its only backup, expert 2, is disabled. A greedy assignment accepts A first and cannot serve B. Allowing one decision to be reversed changes the answer.

```mermaid
sequenceDiagram
    participant B as Token B
    participant X as Expert 0
    participant A as Token A
    participant Y as Expert 1
    A->>X: First assignment
    B->>X: Find a residual path
    X-->>A: Undo the original assignment
    A->>Y: Use the second choice
    X-->>B: Accept the new assignment
```

This is a conceptual view of one augmentation. The [Go regression](routing/routing_test.go) checks the cardinalities directly.

```sh
go test ./routing -run TestRematchingBeatsGreedy -v
```

### The two objectives, in order

Let $p_{te}$ be the softmax probability for token $t$ and expert $e$, and let $x_{te}$ be a binary decision on a shortlisted edge. No token may use more than $k$ edges. No expert may exceed its capacity $C_e$. Binary edges ensure that a token cannot take two slots at the same expert.

The flow algorithm first maximizes the count $F=\sum_{te} x_{te}$. At a fixed count it minimizes

$$
\sum_{te}(1-p_{te})x_{te}=F-\sum_{te}p_{te}x_{te}.
$$

That second stage maximizes retained probability mass. It has no direct reward for touching an expert that generated a synthetic label. It also has no requirement that every token get one route before any token gets two.

```mermaid
flowchart LR
    S((Source)) -->|"capacity k"| T["Token t"]
    T -->|"one unit, cost 1 − p"| E["Expert e"]
    E -->|"capacity C"| Z((Sink))
    E -.->|"reverse after use"| T
```

The [residual network](routing/flow.go) uses vertex potentials to keep the reachable reduced costs nonnegative within numerical tolerance. Each augmentation includes a unit-capacity token-to-expert edge. The algorithm therefore makes one successful augmentation per accepted route. With $A$ directed residual arcs and $V$ vertices, heap-based search costs approximately $O(FA\log V)$. The [algorithm notes](docs/assignment.md) explain the roundoff check and the independent linear relaxation.

### Which policy can revisit a decision?

- **FIFO** considers each token's first $k$ choices in input order. A rejected offer leaves a hole.
- **Priority** sorts those same offers by probability across the batch. It can change the winners without offering any new expert.
- **Fallback** expands consideration to the shortlist and stops accepting offers for a token once it reaches $k$.
- **Deferred** allows an expert to replace its weakest retained offer. It scores an offer by the probability lost if the token must take its next shortlisted option. That next option can itself be unavailable.
- **Optimal** can rearrange a chain of accepted assignments. Use it as an offline reference when batch size permits.

The first four strategies live in [policies.go](routing/policies.go). The [batch builder](routing/batch.go) resolves budgets and candidate order. The [metric checks](routing/metrics.go) enforce fanout, edge uniqueness and capacity before reporting outcomes.

## From a learned gate to a hard assignment

Use Python 3.11 or 3.12 for the study. Keep the Go binary at `bin/routebench`. The following commands assume a shell at the repository root and the previous build.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m experiments.oracle
routing-study --design examples/design.json --out runs/default
```

The run produces `study.json` with training curves, replica observations and intervals, plus `summary.md`. Compare the latter with the [recorded report](examples/summary.md). The [design file](examples/design.json) fixes the random seed and every experimental axis.

Each training replica draws six orthogonal centers in twelve dimensions. A noisy observation has a designated expert given by its generating center. The gate sees 360 training tokens and learns a linear score function with an intercept. The loss combines cross-entropy with a penalty on deviations of the **mean** probability vector from uniform. An analytic gradient and full-batch Adam updates keep the experiment small enough to inspect on a CPU.

The evaluation skew is a mixture weight. With probability 0.55 the generator chooses expert zero directly. Otherwise it chooses uniformly from six experts. The resulting probability of expert zero is 0.625. Twenty-five percent additional capacity can still be insufficient at that particular expert, even if the whole batch has ample room. The [capacity calculation](RESEARCH.md) separates unavoidable slot loss from avoidable concentration.

```mermaid
flowchart TB
    A["One training replica"] --> B["Shared initial weights and training data"]
    B --> C["Penalty 0"]
    B --> D["Penalty 0.25"]
    C --> E["Matched evaluation features"]
    D --> E
    E --> F["Clean logits"]
    E --> G["Same logits plus a fixed shock"]
    F --> H["Route under each policy and capacity"]
    G --> H
    H --> I["Pair outcomes within the replica"]
```

Eight replicas, two penalties, two evaluation priors, three capacity factors and five policies give 480 observations. The same perturbation is shared across assignment methods for a given comparison. Within a batch the tokens compete for slots, so the [resampling code](experiments/analysis.py) uses training replicas as its units.

### A result that distinguishes the objectives

The slice below uses the shifted prior, no balance penalty and capacity factor one. The final column measures how often the assigned expert set changes after adding Gaussian noise with standard deviation 0.12.

| Assignment | Lost slots | Target reached | Route changed |
|---|---:|---:|---:|
| FIFO | 21.9% | 59.9% | 5.7% |
| Priority | 21.9% | 68.5% | 7.0% |
| Fallback | 2.6% | 70.8% | 10.4% |
| Deferred | 2.6% | 70.8% | 11.7% |
| Optimal | 0.0% | 70.3% | 8.9% |

FIFO has the smallest change rate here. A token can remain unserved both before and after the perturbation. Always inspect the acceptance count beside a stability number. The small target-recall difference between fallback and optimal is descriptive. The paired intervals in the report compare each method with FIFO. They cannot establish a direct difference between those two methods.

## A second experiment moves the inputs

![Cross-rack traffic falls from 350 to 226 KiB under matched origins and rises from 376 to 478 KiB after a rack shift.](figures/rack-placement.svg)

Hold token features, logits, targets and ordering fixed. Move the ingress hosts to the opposite rack. Placement fitted on calibration traffic goes from saving 124 KiB to costing 102 KiB more than striped placement. These are means of paired dispatches with zero transfer price. The assignment's retained mass stays at 0.908.

```sh
python -m topology.study --config topology/examples/design.json --out runs/topology
```

This experiment uses eight experts and four hosts, each with two slots. There are 2,520 balanced placements. Coalescing charges a single transfer and return per remote host reached by a token. Two experts on one remote host can share the same activation. Two hosts in one remote rack each require a transfer.

When the coalesced placement faces shifted origins, increasing the price from zero to 0.08 reduces the mean payload from 478 to 334 KiB. Synthetic target recall falls from 0.844 to 0.776. Read [the 288-dispatch report](topology/examples/summary.md) beside the [placement and dispatch assumptions](topology/README.md). These are modeled payload bytes. Link contention, collective padding, communication overlap and actual elapsed time remain unmeasured.

## Verification

```sh
go vet ./...
go test -cover ./...
python -m pytest -q
```

The Go suite checks 120 tiny cases by exhaustive enumeration. [The Python oracle](experiments/oracle.py) checks cardinality and mass with two independent linear programs. In a 64-trial run with seed 83 the largest absolute mean mass gap was below $10^{-15}$. If assignments differ, compare those objectives before investigating tie order. For learning changes, check [the analytic gradient](experiments/training.py) against central differences and rerun the zero-noise stability test.

The [study design](docs/study.md) documents the synthetic populations and coupling. This AI-assisted project contains no trained transformer or measured expert execution. The strongest conclusion it can support concerns the allocation, traffic and uncertainty of the stated routing problem.
