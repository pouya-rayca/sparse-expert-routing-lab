package routing

import (
	"container/heap"
	"sort"
)

type proposal struct {
	token, expert int
	probability   float64
}

func better(a, b proposal) bool {
	if a.probability != b.probability {
		return a.probability > b.probability
	}
	if a.token != b.token {
		return a.token < b.token
	}
	return a.expert < b.expert
}

func (b *Batch) empty() [][]int {
	slots := make([][]int, b.Tokens)
	for i := range slots {
		slots[i] = make([]int, 0, b.K)
	}
	return slots
}

// fifo is the arrival-order baseline. No backup proposals are allowed.
func (b *Batch) fifo() [][]int {
	slots := b.empty()
	left := append([]int(nil), b.Limits...)
	for t, order := range b.Ranking {
		for _, e := range order[:b.K] {
			if left[e] > 0 {
				slots[t] = append(slots[t], e)
				left[e]--
			}
		}
	}
	return slots
}

// greedy admits edges globally in descending probability. A wider shortlist
// lets a rejected token reach experts outside its first K choices.
func (b *Batch) greedy(width int) [][]int {
	queue := make([]proposal, 0, width*b.Tokens)
	for t, order := range b.Ranking {
		for _, e := range order[:width] {
			queue = append(queue, proposal{t, e, b.Prob[t][e]})
		}
	}
	sort.Slice(queue, func(i, j int) bool { return better(queue[i], queue[j]) })
	slots := b.empty()
	left := append([]int(nil), b.Limits...)
	for _, edge := range queue {
		t, e := edge.token, edge.expert
		if len(slots[t]) == b.K || left[e] == 0 {
			continue
		}
		slots[t] = append(slots[t], e)
		left[e]--
	}
	return slots
}

// Experts retain the least preferred accepted proposal at the root.
type held []proposal

func (h held) Len() int           { return len(h) }
func (h held) Less(i, j int) bool { return better(h[j], h[i]) }
func (h held) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *held) Push(x any)        { *h = append(*h, x.(proposal)) }
func (h *held) Pop() any          { a := *h; item := a[len(a)-1]; *h = a[:len(a)-1]; return item }

// deferred considers one token at a time. Experts compare applicants using
// token-relative improvement over the applicant's next candidate. This rule
// prioritizes costly rejections, unlike greedy which uses raw probability.
func (b *Batch) deferred() [][]int {
	accepted := make([]held, b.Experts)
	next := make([]int, b.Tokens)
	count := make([]int, b.Tokens)
	queue := make([]int, b.Tokens)
	for t := range queue {
		queue[t] = t
	}
	for len(queue) > 0 {
		t := queue[0]
		queue = queue[1:]
		for count[t] < b.K && next[t] < b.Width {
			pos := next[t]
			next[t]++
			e := b.Ranking[t][pos]
			if b.Limits[e] == 0 {
				continue
			}
			margin := b.Prob[t][e]
			if pos+1 < len(b.Ranking[t]) {
				margin -= b.Prob[t][b.Ranking[t][pos+1]]
			}
			offer := proposal{t, e, margin}
			pool := &accepted[e]
			if pool.Len() == b.Limits[e] {
				if !better(offer, (*pool)[0]) {
					continue
				}
				evicted := heap.Pop(pool).(proposal).token
				count[evicted]--
				if next[evicted] < b.Width {
					queue = append(queue, evicted)
				}
			}
			heap.Push(pool, offer)
			count[t]++
		}
	}
	slots := b.empty()
	for e, pool := range accepted {
		for _, offer := range pool {
			slots[offer.token] = append(slots[offer.token], e)
		}
	}
	return slots
}
