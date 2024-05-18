// routebench reads one microbatch per line and emits ordered results.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/pouya-rayca/sparse-expert-routing-lab/routing"
	"io"
	"os"
)

func stream(in io.Reader, out io.Writer) error {
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 64*1024), 32<<20)
	line := 0
	encoder := json.NewEncoder(out)
	for scanner.Scan() {
		line++
		dec := json.NewDecoder(bytes.NewReader(scanner.Bytes()))
		dec.DisallowUnknownFields()
		var req routing.Request
		if err := dec.Decode(&req); err != nil {
			return fmt.Errorf("line %d: %w", line, err)
		}
		if err := dec.Decode(new(any)); err != io.EOF {
			return fmt.Errorf("line %d has trailing input", line)
		}
		result, err := routing.Evaluate(req)
		if err != nil {
			return fmt.Errorf("line %d: %w", line, err)
		}
		if err := encoder.Encode(result); err != nil {
			return err
		}
	}
	return scanner.Err()
}

func main() {
	if len(os.Args) > 1 {
		fmt.Fprintln(os.Stderr, "usage: routebench < requests.jsonl")
		os.Exit(2)
	}
	if err := stream(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
