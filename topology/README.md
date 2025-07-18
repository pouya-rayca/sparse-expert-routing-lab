# When does expert placement survive a shift in request origins?

An expert-parallel router can preserve gate quality while sending considerably more data through a rack uplink. This controlled experiment freezes token features, logits, targets and ordering, then moves the ingress hosts. Placement decisions use an earlier batch. They never see the held-out traffic.

## Run from the repository root

```sh
python -m pip install -e '.[test]'
python -m pytest -q topology/tests
python -m topology.study --config topology/examples/design.json --out runs/topology
```

The Python implementation uses the repository's [learned gate](../experiments/training.py) and the SciPy HiGHS backend. It runs without a GPU, network access or external data after installation. The [default design](examples/design.json) produces 288 dispatches and two output files. The JSON file retains each placement, route matrix, expert load, host-to-host traffic and synthetic target recall. The Markdown file contains paired intervals and per-condition means. A [recorded report](examples/summary.md) is provided for comparison.

## What moved

Eight independently trained gates each receive a calibration stream and two matched evaluations. The offline optimizer selects two experts per token. At zero transfer price it maximizes gate mass only. Holding that objective fixed gives these mean round-trip cross-rack payloads for 24 tokens.

| Evaluation source | Striped | Coalesced placement | Paired difference, 95% interval |
|---|---:|---:|---:|
| Matched to calibration | 350 KiB | 226 KiB | −124 KiB [−172, −90] |
| Moved to opposite rack | 376 KiB | 478 KiB | +102 KiB [+64, +146] |

Mean retained mass stayed at 0.908 in all four cases. With shifted origins, increasing the transfer price to 0.08 brought coalesced traffic down to 334 KiB while synthetic target recall fell from 0.844 to 0.776. An operator choosing a price from a held-out sweep would need a further independent evaluation.

## Protocol

```mermaid
flowchart TD
  A[Train gate on feature clusters] --> B[Calibration top-k demand]
  B --> C[Fit linear and coalesced placements]
  A --> D[Held-out token logits]
  D --> E[Original ingress]
  D --> F[Move ingress only]
  C --> G[Fixed placement and capacity]
  E --> G
  F --> G
  G --> H[Online reservation policy]
  G --> I[Offline bundle optimization]
  H --> J[Reconstruct bytes and retained mass]
  I --> J
  J --> K[Paired bootstrap over gate replicas]
```

The training set has 420 synthetic tokens. Each expert's cluster has a preferred ingress, randomized per replica under a balanced assignment. For both calibration and evaluation, 85% of source draws choose the preferred ingress and the remainder choose a uniform host. Thus locality carries label information by construction. Evaluation uses an independent feature draw. The shifted arm rotates each source by half the host count, which moves every request across racks for the supplied four-host layout. Custom rack lists may behave differently.

### Calibration

[Placement](placement.py) assigns each expert to one host. The striped baseline cycles through hosts in index order. The linear baseline assigns experts to slots by minimizing a sum over individual expert transfers. The coalesced baseline enumerates all balanced placements and charges one transfer per distinct remote host reached by a token. If two active experts share a host, coalescing saves one activation and its return. The default eight experts and two slots on each of four hosts give 2,520 placements. The default search budget is 10,000. Both fitted placements use unconstrained top-k preferences, so their calibration objective differs from the eventual capacity-constrained dispatch.

### Dispatch

For token t and expert bundle B of size k, define a reward from gate probabilities p, placement h, source s and transfer price λ.

$$
R(t,B) = \sum_{e\in B}p_{te}
 - \lambda\sum_{j\in\{h(e):e\in B\}}d(s_t,j)
$$

The default one-way cost d is zero for a local expert, one for another host in the same rack and four across racks. The offline mixed-integer program chooses exactly one bundle for each token, with each expert serving at most C tokens. Every token can reach every expert. C is the ceiling of total requested slots divided by expert count. Under the supplied design capacity is exactly saturated, so per-expert load is fixed even when link loads change. The number of binary variables is the token count times the number of k-subsets of experts. The implementation refuses more than 100,000 variables by default and raises on timeouts. Its optimality claim applies only to the fixed placement and stated numerical solver tolerances.

The online policy considers bundles by descending immediate reward. Before committing, it checks that the remaining expert capacities r can cover h future tokens.

$$
\sum_e\min(r_e,h) \ge k h
$$

Given full reachability, any subset of future tokens of size m needs km assignments and each expert can contribute at most m. The left side divided by m is nonincreasing with m, so checking the full remaining batch suffices. For example, four tokens selecting two experts each from four experts of capacity two can starve the final token if the first three use only experts 0, 1 and 2. This check forces the third token to leave at least two distinct experts available. The implementation vectorizes reward computation across the batch. Each online choice depends only on the current scores, committed history and known remaining count. The proof does not apply to restricted candidate lists.

### Accounting and uncertainty

The [accountant](fabric.py) reconstructs sends from routes. Each remote host receives one payload per participating token and returns a reduced vector of the same size. The matrix sums sends and transposed returns. A token touching two hosts in a remote rack still needs two payloads. The default vector is 8,192 bytes. Serialization, latency, collective padding, communication overlap, expert migration and gradients are excluded. Results are payload estimates. No wall-clock speedup follows from them.

The objective gap compares each online result with the offline optimum for the same price and placement. Bootstrap intervals compare a condition with **striped placement at zero price** for the same policy and source regime. Contrasts at positive prices combine two interventions. Resampling uses 2,000 draws over paired training replicas. Tokens share capacity and cannot be treated as independent samples. Eight replicas give a small empirical distribution, so these percentile intervals are descriptive. Solver ties and numerical-library differences can change routes without changing the optimum.

### Using a different gate

```python
from topology import Batch, Fabric, Placement, evaluate, optimize, reserve

fabric = Fabric(racks=(0, 1), slots=2)
batch = Batch(logits=[[2.0, 1.0, 0.0, -1.0], [1.0, 0.0, 2.0, -1.0]], sources=[0, 1])
plan = Placement.striped(fabric)
options = dict(k=2, capacity=1, price=0.02)
for router in (reserve, optimize):
    routes = router(batch, plan, **options)
    print(evaluate(batch, plan, routes, **options))
```

Logits must be finite and unnormalized. Host and expert indices start at zero. Labels are optional and used only to score recall. [Tests](tests/test_dispatch.py) independently enumerate small assignments and placements, reconstruct traffic by hand, enforce capacity and check that modifying future tokens cannot affect earlier reservations.
