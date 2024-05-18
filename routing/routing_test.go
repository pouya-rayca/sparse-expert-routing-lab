package routing

import (
	"math"
	"math/rand"
	"reflect"
	"testing"
)

func demo() Request {
	return Request{Logits: [][]float64{{3, 1, 0}, {5, 1, 2}, {7, 1, 3}, {4, 0, 1}}, K: 2, Factor: 1, Policies: []string{"fifo", "priority", "fallback", "deferred", "optimal"}}
}

func TestRejectMalformed(t *testing.T) {
	for _, change := range []func(*Request){
		func(r *Request) { r.K = 0 },
		func(r *Request) { r.K = 4 },
		func(r *Request) { r.Factor = math.NaN() },
		func(r *Request) { r.Factor = 0 },
		func(r *Request) { r.Capacities = []int{1, 1, 1} },
		func(r *Request) { r.Factor = 0; r.Capacities = []int{1, 1, -1} },
		func(r *Request) { r.Candidates = 1 },
		func(r *Request) { r.Temperature = -1 },
		func(r *Request) { r.Policies = append(r.Policies, "unknown") },
		func(r *Request) { r.Policies = append(r.Policies, "fifo") },
		func(r *Request) { r.Logits[0][1] = math.Inf(1) },
		func(r *Request) { r.Logits[1] = []float64{1} },
		func(r *Request) { r.Logits = nil },
	} {
		r := demo()
		change(&r)
		if _, err := Evaluate(r); err == nil {
			t.Errorf("accepted %+v", r)
		}
	}
}

func TestScoreRejectsBadAllocations(t *testing.T) {
	r := demo()
	r.Candidates = 2
	b, err := Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range [][][]int{{}, {{1, 1}, {}, {}, {}}, {{2}, {}, {}, {}}, {{0}, {0}, {0}, {0}}, {{1, 0, 2}, {}, {}, {}}} {
		if _, err := b.Score(x); err == nil {
			t.Errorf("accepted %v", x)
		}
	}
}

func TestExtremeLogits(t *testing.T) {
	p, order, err := normalize([]float64{1e6, -1e9, -1e8, 1e6}, 0.1)
	if err != nil || !reflect.DeepEqual(order, []int{0, 3, 2, 1}) || p[0] != 0.5 {
		t.Fatal(p, order, err)
	}
}

func TestZeroCapacity(t *testing.T) {
	r := demo()
	r.Factor = 0
	r.Capacities = []int{0, 0, 0}
	result, err := Evaluate(r)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range result.Routes {
		if x.Metrics.Dropped != 1 || x.Metrics.SlotLoss != 1 || x.Metrics.Mass != 0 {
			t.Fatal(x)
		}
	}
}

func TestRematchingBeatsGreedy(t *testing.T) {
	// Token 0 strongly prefers expert 0, but can fall back to 1. Token 1
	// can reach only 0 and the disabled expert 2.
	r := Request{Logits: [][]float64{{6, 2, 0}, {3, 0, 2}}, K: 1, Candidates: 2, Capacities: []int{1, 1, 0}, Policies: []string{"optimal", "fallback"}}
	x, err := Evaluate(r)
	if err != nil {
		t.Fatal(err)
	}
	if x.Routes["fallback"].Metrics.Accepted != 1 || x.Routes["optimal"].Metrics.Accepted != 2 {
		t.Fatal(x)
	}
}

func TestNoPressure(t *testing.T) {
	r := demo()
	r.Factor = 4
	x, err := Evaluate(r)
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range x.Routes {
		if a.Metrics.Full != 1 || a.Metrics.FallbackShare > 0 || a.Metrics.Regret > 1e-12 {
			t.Fatal(a)
		}
	}
}

// Exhaustive search enumerates the independent edge inclusion decisions
// without using residual paths, potentials or the policy implementation.
func exhaustive(b *Batch) (int, float64) {
	remaining := append([]int(nil), b.Limits...)
	bestCount, bestMass := -1, 0.
	var visit func(int, int, int, float64)
	visit = func(edge, used, accepted int, mass float64) {
		if edge == b.Width*b.Tokens {
			if accepted > bestCount || accepted == bestCount && mass > bestMass {
				bestCount, bestMass = accepted, mass
			}
			return
		}
		t, j := edge/b.Width, edge%b.Width
		if j == 0 {
			used = 0
		}
		e := b.Ranking[t][j]
		visit(edge+1, used, accepted, mass)
		if remaining[e] > 0 && used < b.K {
			remaining[e]--
			visit(edge+1, used+1, accepted+1, mass+b.Prob[t][e])
			remaining[e]++
		}
	}
	visit(0, 0, 0, 0)
	return bestCount, bestMass / float64(b.Tokens)
}

func TestFlowAgainstEnumeration(t *testing.T) {
	rng := rand.New(rand.NewSource(70))
	for trial := 0; trial < 120; trial++ {
		r := demo()
		r.Logits = r.Logits[:3]
		r.Factor = 0
		r.K = 1 + rng.Intn(3)
		r.Candidates = r.K + rng.Intn(4-r.K)
		r.Capacities = []int{rng.Intn(4), rng.Intn(4), rng.Intn(4)}
		for _, row := range r.Logits {
			for i := range row {
				row[i] = float64(rng.Intn(6))
			}
		}
		b, err := Prepare(r)
		if err != nil {
			t.Fatal(err)
		}
		x, err := Evaluate(r)
		if err != nil {
			t.Fatal(err)
		}
		n, mass := exhaustive(b)
		best := x.Routes["optimal"].Metrics
		if n != best.Accepted || math.Abs(mass-best.Mass) > 1e-10 {
			t.Fatal(r, n, mass, best)
		}
		for policy, y := range x.Routes {
			if y.Metrics.Accepted > n {
				t.Fatal(policy, y)
			}
		}
	}
}
