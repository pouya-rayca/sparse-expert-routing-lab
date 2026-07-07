# Sparse expert routing under capacity pressure

A token asks for two experts. Its first choice is full, its second choice has one slot left, and another token needs that same slot. Should the router honor arrival order, rank by confidence, or reconsider its earlier decisions?

This research lab trains a small linear gate on synthetic populations, dispatches identical batches through five Go assignment policies and compares capacity loss, target coverage and sensitivity to logit noise. An independent SciPy optimization checks the offline flow solution.

**[Study guide · How much slot loss is unavoidable?](RESEARCH.md)**

At a capacity factor of 0.75, even a perfect allocation must drop 25% of requests for expert slots. At 1.25, the FIFO router still loses 16.5% despite excess total capacity in the shifted experiment.

## Does expert placement survive a change in request origins?

Across [288 simulated dispatches](topology/examples/summary.md), changing ingress hosts exposed a tradeoff between local traffic and gate quality. An exhaustive placement search and a capacity-constrained assignment solver separate the two effects. Traffic is measured in payload bytes.

[Topology-aware expert placement](topology/README.md) · [Study implementation](topology/)

```mermaid
flowchart LR
    A["Synthetic populations"] --> B["Train a gate with NumPy"]
    B --> C["Clean and perturbed logits"]
    C --> D["Go assignment engine"]
    D --> E["Paired replica bootstrap"]
    C --> F["SciPy linear programs"]
    D --> G["Agreement on slots and mass"]
    F --> G
```

## What filling every slot buys

For the shifted evaluation population, train without a balance penalty and set capacity factor to one. Each replica requests 96 slots from six experts. The study averages eight independent replicas.

| Assignment | Lost slots | Target expert reached | Tokens changing route after noise |
| --- | ---: | ---: | ---: |
| Arrival order | 21.9% | 59.9% | 5.7% |
| Confidence priority | 21.9% | 68.5% | 7.0% |
| Greedy fallback | 2.6% | 70.8% | 10.4% |
| Deferred proposals | 2.6% | 70.8% | 11.7% |
| Maximum flow with affinity costs | 0.0% | 70.3% | 8.9% |

The flow objective filled every slot in this slice. Its mean target recall was slightly below greedy fallback. These are averages on a controlled fixture and the small difference alone does not establish a policy ranking. See [all 60 configurations](examples/summary.md) and the [study design](docs/study.md).

## Run locally

Use Go 1.22 or later and Python 3.11 or 3.12. Runs are CPU-only. No model downloads, GPU runtime or external service are required.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
go build -o bin/routebench ./cmd/routebench
bin/routebench < examples/requests.jsonl
python -m experiments.oracle
routing-study --design examples/design.json --out runs/default
```

The study writes `study.json` with training curves, per-replica observations and bootstrap intervals, plus a readable `summary.md`. Change one axis in [the design](examples/design.json) to rerun an ablation. The Go engine also accepts your own score matrices through a [JSON Lines interface](docs/protocol.md).

## Implementation map

| Concern | Entry point |
| --- | --- |
| Gate objective, analytic gradient and Adam training | [training.py](experiments/training.py) |
| Candidate construction and dispatch | [batch.go](routing/batch.go) |
| Streaming, greedy and proposal rules | [policies.go](routing/policies.go) |
| Residual network and shortest path oracle | [flow.go](routing/flow.go) |
| Post-dispatch invariants | [metrics.go](routing/metrics.go) |
| Paired resampling and route stability | [analysis.py](experiments/analysis.py) |
| Independent two-stage linear optimization | [oracle.py](experiments/oracle.py) |

## Verification

```sh
go vet ./...
go test -cover ./...
python -m pytest -q
```

The Go suite compares the flow oracle to exhaustive edge enumeration in 120 small cases. Python tests check analytic gradients by central differences, cross-check flow against HiGHS and verify exact stability at zero noise. See [the algorithms and verification notes](docs/assignment.md).

## Scope

All inputs and reported results are synthetic. The gate learns a known preferred expert from noisy features. This design omits expert execution, communication latency, token mixing and language-model loss. It measures routing behavior under explicit constraints. It cannot predict end-to-end performance on a trained transformer.

## Provenance

This project was developed with AI assistance. The supplied workloads are synthetic.
