// Package routing compares sparse token-to-expert assignment rules with hard
// per-expert budgets. It does not evaluate expert networks or combine outputs.
package routing

import (
	"fmt"
	"math"
	"sort"
)

const MaxEdges = 1 << 20

// Request describes one microbatch. Capacities override the uniform capacity
// formula and are useful for heterogeneous hardware or unavailable experts.
type Request struct {
	ID          string      `json:"id"`
	Logits      [][]float64 `json:"logits"`
	K           int         `json:"k"`
	Factor      float64     `json:"factor,omitempty"`
	Capacities  []int       `json:"capacities,omitempty"`
	Candidates  int         `json:"candidates,omitempty"`
	Temperature float64     `json:"temperature,omitempty"`
	Policies    []string    `json:"policies"`
}

// Batch holds normalized probabilities and a deterministic preference order.
type Batch struct {
	Tokens  int
	Experts int
	K       int
	Width   int
	Limits  []int
	Prob    [][]float64
	Ranking [][]int
}

type Result struct {
	ID       string                `json:"id"`
	Capacity []int                 `json:"capacity"`
	Routes   map[string]Allocation `json:"routes"`
}

// Allocation lists the accepted experts of each token in increasing ID order.
// An empty slice indicates a fully dropped token.
type Allocation struct {
	Experts [][]int `json:"experts"`
	Loads   []int   `json:"loads"`
	Metrics Metrics `json:"metrics"`
}

func Prepare(req Request) (*Batch, error) {
	n := len(req.Logits)
	if n == 0 || len(req.Logits[0]) == 0 {
		return nil, fmt.Errorf("nonempty logits required")
	}
	e := len(req.Logits[0])
	if e > MaxEdges/n {
		return nil, fmt.Errorf("matrix exceeds %d entries", MaxEdges)
	}
	if req.K < 1 || req.K > e {
		return nil, fmt.Errorf("k must be in [1,%d]", e)
	}
	width := req.Candidates
	if width == 0 {
		width = e
	}
	if width < req.K || width > e {
		return nil, fmt.Errorf("candidate width must be in [k,experts]")
	}
	temp := req.Temperature
	if temp == 0 {
		temp = 1
	}
	if !finite(temp) || temp < 1e-8 || temp > 1e8 {
		return nil, fmt.Errorf("temperature outside [1e-8,1e8]")
	}
	limits, err := capacity(req, n, e)
	if err != nil {
		return nil, err
	}
	b := &Batch{Tokens: n, Experts: e, K: req.K, Width: width, Limits: limits, Prob: make([][]float64, n), Ranking: make([][]int, n)}
	for t, row := range req.Logits {
		if len(row) != e {
			return nil, fmt.Errorf("unexpected width at token %d", t)
		}
		probs, ranking, err := normalize(row, temp)
		if err != nil {
			return nil, fmt.Errorf("token %d: %w", t, err)
		}
		b.Prob[t] = probs
		b.Ranking[t] = ranking[:width]
	}
	return b, nil
}

func capacity(req Request, n, e int) ([]int, error) {
	if req.Capacities != nil {
		if req.Factor != 0 || len(req.Capacities) != e {
			return nil, fmt.Errorf("use a capacity vector or a factor")
		}
		for _, c := range req.Capacities {
			if c < 0 || c > n {
				return nil, fmt.Errorf("capacity outside [0,tokens]")
			}
		}
		return append([]int(nil), req.Capacities...), nil
	}
	if !finite(req.Factor) || req.Factor <= 0 {
		return nil, fmt.Errorf("positive capacity factor required")
	}
	cap := int(math.Ceil(math.Min(float64(n), req.Factor*float64(n*req.K)/float64(e))))
	limits := make([]int, e)
	for i := range limits {
		limits[i] = cap
	}
	return limits, nil
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

func normalize(logits []float64, temperature float64) ([]float64, []int, error) {
	peak := math.Inf(-1)
	for _, x := range logits {
		if !finite(x) {
			return nil, nil, fmt.Errorf("nonfinite logit")
		}
		peak = math.Max(peak, x)
	}
	p := make([]float64, len(logits))
	ranks := make([]int, len(logits))
	sum := 0.
	for j, x := range logits {
		p[j] = math.Exp((x - peak) / temperature)
		sum += p[j]
		ranks[j] = j
	}
	for j := range p {
		p[j] /= sum
	}
	// Rank by the logits to preserve ordering even when exp underflows.
	sort.Slice(ranks, func(i, j int) bool {
		a, b := ranks[i], ranks[j]
		return logits[a] > logits[b] || logits[a] == logits[b] && a < b
	})
	return p, ranks, nil
}

// Evaluate fails the entire request if a policy is unknown or an assignment
// violates the contract. Every policy sees the same immutable score matrix.
func Evaluate(req Request) (Result, error) {
	b, err := Prepare(req)
	if err != nil {
		return Result{}, err
	}
	if len(req.Policies) == 0 {
		return Result{}, fmt.Errorf("no policies requested")
	}
	result := Result{ID: req.ID, Capacity: b.Limits, Routes: make(map[string]Allocation)}
	for _, name := range req.Policies {
		if _, ok := result.Routes[name]; ok {
			return Result{}, fmt.Errorf("duplicate policy %q", name)
		}
		var selected [][]int
		switch name {
		case "fifo":
			selected = b.fifo()
		case "priority":
			selected = b.greedy(b.K)
		case "fallback":
			selected = b.greedy(b.Width)
		case "deferred":
			selected = b.deferred()
		case "optimal":
			selected, err = b.optimal()
		default:
			return Result{}, fmt.Errorf("unknown policy %q", name)
		}
		if err != nil {
			return Result{}, err
		}
		alloc, err := b.Score(selected)
		if err != nil {
			return Result{}, fmt.Errorf("%s: %w", name, err)
		}
		result.Routes[name] = alloc
	}
	return result, nil
}
