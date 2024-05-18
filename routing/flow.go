package routing

import (
	"container/heap"
	"fmt"
	"math"
)

type arc struct {
	to, back, room int
	cost           float64
}
type network [][]arc

func (g network) add(u, v, capacity int, cost float64) {
	forward := arc{v, len(g[v]), capacity, cost}
	backward := arc{u, len(g[u]), 0, -cost}
	g[u] = append(g[u], forward)
	g[v] = append(g[v], backward)
}

type candidate struct {
	vertex int
	dist   float64
}
type frontier []candidate

func (f frontier) Len() int { return len(f) }
func (f frontier) Less(i, j int) bool {
	return f[i].dist < f[j].dist || f[i].dist == f[j].dist && f[i].vertex < f[j].vertex
}
func (f frontier) Swap(i, j int) { f[i], f[j] = f[j], f[i] }
func (f *frontier) Push(x any)   { *f = append(*f, x.(candidate)) }
func (f *frontier) Pop() any     { a := *f; v := a[len(a)-1]; *f = a[:len(a)-1]; return v }

// push finds the shortest residual path with reduced costs, then sends one
// unit of flow. A reverse arc permits an earlier assignment to be displaced.
func (g network) push(source, sink int, potential []float64) (bool, error) {
	dist := make([]float64, len(g))
	parent := make([]int, len(g))
	incoming := make([]int, len(g))
	for i := range dist {
		dist[i] = math.Inf(1)
	}
	dist[source] = 0
	queue := frontier{{source, 0}}
	for queue.Len() > 0 {
		current := heap.Pop(&queue).(candidate)
		u := current.vertex
		if dist[u] != current.dist {
			continue
		}
		for j, a := range g[u] {
			if a.room == 0 {
				continue
			}
			reduced := a.cost + potential[u] - potential[a.to]
			if reduced < -1e-9 {
				return false, fmt.Errorf("negative reduced cost %.9g", reduced)
			}
			d := dist[u] + math.Max(0, reduced)
			if d < dist[a.to] {
				parent[a.to] = u
				incoming[a.to] = j
				dist[a.to] = d
				heap.Push(&queue, candidate{a.to, d})
			}
		}
	}
	if math.IsInf(dist[sink], 1) {
		return false, nil
	}
	for i, d := range dist {
		if finite(d) {
			potential[i] += d
		}
	}
	for v := sink; v != source; v = parent[v] {
		a := &g[parent[v]][incoming[v]]
		a.room--
		g[v][a.back].room++
	}
	return true, nil
}

// optimal lexicographically maximizes accepted slots and then probability
// mass. It is an offline oracle restricted to the same candidate graph.
func (b *Batch) optimal() ([][]int, error) {
	if int64(b.Tokens*b.Width)*int64(b.Tokens*b.K) > 30_000_000 || b.Experts > 4096 {
		return nil, fmt.Errorf("flow oracle exceeds small-batch budget")
	}
	source := b.Tokens + b.Experts
	sink := source + 1
	graph := make(network, sink+1)
	for t, order := range b.Ranking {
		graph.add(source, t, b.K, 0)
		for _, e := range order {
			graph.add(t, b.Tokens+e, 1, 1-b.Prob[t][e])
		}
	}
	for e, c := range b.Limits {
		graph.add(b.Tokens+e, sink, c, 0)
	}
	potential := make([]float64, len(graph))
	for {
		pushed, err := graph.push(source, sink, potential)
		if err != nil {
			return nil, err
		}
		if !pushed {
			break
		}
	}
	selected := b.empty()
	for t := range selected {
		for _, a := range graph[t] {
			if a.to != source && a.room == 0 {
				selected[t] = append(selected[t], a.to-b.Tokens)
			}
		}
	}
	return selected, nil
}
