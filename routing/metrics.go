package routing

import (
	"fmt"
	"math"
	"sort"
)

// Metrics separates slot loss, token loss and expected retained affinity.
// Mass is averaged over all tokens, including zero contribution from drops.
type Metrics struct {
	Accepted      int     `json:"accepted"`
	SlotLoss      float64 `json:"slot_loss"`
	Dropped       float64 `json:"dropped"`
	Full          float64 `json:"full"`
	FallbackShare float64 `json:"fallback_share"`
	Mass          float64 `json:"mass"`
	IdealMass     float64 `json:"ideal_mass"`
	Regret        float64 `json:"regret"`
	LoadCV        float64 `json:"load_cv"`
	Utilization   float64 `json:"utilization"`
}

func (b *Batch) Score(selected [][]int) (Allocation, error) {
	if len(selected) != b.Tokens {
		return Allocation{}, fmt.Errorf("token count mismatch")
	}
	clean := b.empty()
	loads := make([]int, b.Experts)
	m := Metrics{}
	fallback := 0
	for t, ids := range selected {
		if len(ids) > b.K {
			return Allocation{}, fmt.Errorf("token %d exceeds fanout", t)
		}
		if len(ids) == 0 {
			m.Dropped++
		}
		if len(ids) == b.K {
			m.Full++
		}
		rank := make(map[int]int, b.Width)
		for i, e := range b.Ranking[t] {
			rank[e] = i
			if i < b.K {
				m.IdealMass += b.Prob[t][e]
			}
		}
		for _, e := range ids {
			i, ok := rank[e]
			if !ok {
				return Allocation{}, fmt.Errorf("unexpected or repeated pair (%d,%d)", t, e)
			}
			delete(rank, e)
			if i >= b.K {
				fallback++
			}
			loads[e]++
			if loads[e] > b.Limits[e] {
				return Allocation{}, fmt.Errorf("capacity violation at expert %d", e)
			}
			m.Accepted++
			m.Mass += b.Prob[t][e]
			clean[t] = append(clean[t], e)
		}
		sort.Ints(clean[t])
	}
	n := float64(b.Tokens)
	m.Mass /= n
	m.IdealMass /= n
	m.Regret = math.Max(0, m.IdealMass-m.Mass)
	m.Full /= n
	m.Dropped /= n
	m.SlotLoss = 1 - float64(m.Accepted)/(n*float64(b.K))
	total := 0
	for _, c := range b.Limits {
		total += c
	}
	if total > 0 {
		m.Utilization = float64(m.Accepted) / float64(total)
	}
	if m.Accepted > 0 {
		m.FallbackShare = float64(fallback) / float64(m.Accepted)
		mu := float64(m.Accepted) / float64(b.Experts)
		for _, load := range loads {
			m.LoadCV += math.Pow((float64(load)-mu)/mu, 2)
		}
		m.LoadCV = math.Sqrt(m.LoadCV / float64(b.Experts))
	}
	return Allocation{Experts: clean, Loads: loads, Metrics: m}, nil
}
