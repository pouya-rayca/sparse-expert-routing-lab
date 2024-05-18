package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestStreamOrderAndFailure(t *testing.T) {
	first := `{"id":"a","logits":[[1]],"k":1,"factor":1,"policies":["fifo"]}`
	var out bytes.Buffer
	err := stream(strings.NewReader(first+"\n"+first+"\n{}"), &out)
	if err == nil || !strings.Contains(err.Error(), "line 3") || strings.Count(out.String(), "\n") != 2 {
		t.Fatal(err, out.String())
	}
}
func TestStrictSchema(t *testing.T) {
	for _, line := range []string{"", "{} {}", "{\"extra\":2}", "["} {
		var out bytes.Buffer
		if stream(strings.NewReader(line+"\n"), &out) == nil || out.Len() != 0 {
			t.Fatal(line)
		}
	}
}
