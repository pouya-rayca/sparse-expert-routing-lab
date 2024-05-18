# Routing protocol

Compile the Go engine at the repository root. Every nonempty input line must contain one request object. The process writes one result per successful request and exits on the first invalid line. Earlier results remain on standard output. Use unique IDs to correlate records.

```sh
go build -o bin/routebench ./cmd/routebench
bin/routebench < examples/requests.jsonl
```

## Request fields

| Field | Meaning |
| --- | --- |
| `id` | Opaque string echoed in the result |
| `logits` | Rectangular matrix of finite unnormalized scores, one row per token |
| `k` | Requested slots per token from 1 through expert count |
| `factor` | Positive multiplier for uniform expert capacities |
| `capacities` | Alternative to factor. One integer per expert, each from zero through token count |
| `candidates` | Optional shortlist width from k through expert count. Omission or zero considers all experts for fallback policies |
| `temperature` | Positive scaling divisor between 10⁻⁸ and 10⁸. Omission or zero selects one |
| `policies` | Nonempty list of unique policy names described in [assignment](assignment.md) |

Use exactly one budget mechanism. Inputs are limited to 32 MiB per line and 1,048,576 score entries. The flow oracle rejects more than 4,096 experts or a product of candidate edges and requested slots above 30 million. The Python verifier has its own 20,000-variable limit. The interface targets trusted local data.

## Results

The response returns the ID, resolved capacity vector and a map of policies. A policy contains `experts`, an array of sorted expert ID lists aligned to tokens, plus `loads` and `metrics`. An empty list means no accepted route. The assignment engine validates all accepted edges, fanout, uniqueness and per-expert capacity.

| Metric | Definition |
| --- | --- |
| `accepted` | Number of admitted token-expert pairs |
| `slot_loss` | One minus the accepted fraction of requested slots |
| `dropped` | Fraction of tokens with no assignments |
| `full` | Fraction of tokens with k assignments |
| `fallback_share` | Share of admitted edges outside the original top k |
| `mass` | Accepted probability per token |
| `ideal_mass` | Unconstrained top-k probability per token |
| `regret` | Ideal mass minus accepted mass |
| `load_cv` | Population standard deviation of loads divided by mean load |
| `utilization` | Accepted slots divided by available slots |

Empty denominators in utilization, fallback share and load variation return zero by convention. A load coefficient of variation of zero can mean that no work ran. Inspect accepted counts before interpreting balance.

## Failure analysis

To investigate a surprising result, preserve the original token order and exact logits. Start with a two-token case and a capacity vector that turns one expert off. Compare candidate width k with full width. Finally permute token order and restore row indices before comparing memberships. Arrival order is part of FIFO’s definition. Other rules can also depend on row IDs when scores tie.
