# How much slot loss is unavoidable?

[Study design](docs/study.md) · [Gate training](experiments/training.py) · [Flow solver](routing/flow.go) · [Independent optimizer](experiments/oracle.py)

## Count the places before fitting a gate

The [design](examples/design.json) requests two distinct experts for each of 48 tokens. Six experts share a uniform capacity. At a capacity factor of 0.75, each can accept 12 tokens. At most 72 of 96 requested assignments can be honored even when every expert is reachable.

The table compares this arithmetic lower bound with the [observed averages](examples/summary.md) across eight replicas at evaluation skew 0.55 and zero training balance penalty. The final column compares the actual loss of two dispatch rules on the same setting.

| Capacity factor | Total slots | Minimum loss from budget | FIFO loss | Flow loss | FIFO minus flow |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 72 | 25.0% | 31.9% | 25.0% | 6.9 pp |
| 1.00 | 96 | 0% | 21.9% | 0% | 21.9 pp |
| 1.25 | 120 | 0% | 16.5% | 0% | 16.5 pp |

These rounded percentages measure lost assignments. A token that receives one of two experts loses one assignment but still reaches an expert.

## Check the lower bound

Run this from the repository root with Python. The arithmetic uses only the requested slots and budget. It deliberately omits the candidate lists.

```sh
python - <<'PYTHON'
import json
from math import ceil
from pathlib import Path

design = json.loads(Path("examples/design.json").read_text())
experts = design["experts"]
requested = design["tokens"] * design["k"]
for factor in design["factors"]:
    slots = experts * min(design["tokens"], ceil(factor * requested / experts))
    print(factor, slots, max(0, requested - slots) / requested)
PYTHON
```

## What the lower bound misses

Candidate restrictions can make some expert capacity unusable. For example, ten tokens that all request two experts and collectively shortlist only three experts need 20 slots in that neighborhood. Three experts with six slots each can serve at most 18 of them, regardless of unused capacity elsewhere.

The [assignment rules](docs/assignment.md) also differ in what they can inspect. FIFO considers the first two experts and commits irreversibly. The flow solution can use the full shortlist of four and rematch earlier tokens. The difference in the table combines both freedoms. To isolate rematching, compare flow with greedy fallback at the same shortlist width.

## Check the objective against the application

At factor 1, flow preserves all slots while its target recall is 0.703. Greedy fallback loses 2.6% of slots and reaches a target on 0.708 of tokens. The flow solver optimizes cardinality and retained gate probability. A latent target is available only in the synthetic evaluation. For downstream accuracy, measure the actual expert outputs under matched routing changes.

## Related experiment

[Topology-aware expert placement](topology/README.md)

Across [288 simulated dispatches](topology/examples/summary.md), changing ingress hosts exposed a tradeoff between local traffic and gate quality. An exhaustive placement search and a capacity-constrained assignment solver separate the two effects. Traffic is measured in payload bytes.
