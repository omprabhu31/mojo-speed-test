package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"strconv"
	"sync"
	"time"
)

type layer struct {
	in, out            int
	initialW, initialB []float32
	w, b, dw, db       []float32
	mw, mb, vw, vb     []float32
	activation, delta  []float32
}

type trainer struct {
	layers                             [3]layer
	x                                  []float32
	labels                             []int32
	rows, batch, workers, cursor, step int
}

func readFloats(file io.Reader, n int) ([]float32, error) {
	values := make([]float32, n)
	return values, binary.Read(file, binary.LittleEndian, values)
}

func openTrainer(path string, batch, workers int) (*trainer, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	var shape [6]int32
	if err := binary.Read(file, binary.LittleEndian, &shape); err != nil {
		return nil, err
	}
	for _, dim := range shape {
		if dim <= 0 || dim > 65536 {
			return nil, fmt.Errorf("invalid fixture shape")
		}
	}
	rows := int(shape[0])
	if batch < 1 || rows%batch != 0 {
		return nil, fmt.Errorf("batch does not divide fixture")
	}
	m := &trainer{rows: rows, batch: batch, workers: workers, labels: make([]int32, rows)}
	m.x, err = readFloats(file, rows*int(shape[1]))
	if err != nil {
		return nil, err
	}
	if err := binary.Read(file, binary.LittleEndian, m.labels); err != nil {
		return nil, err
	}
	for _, label := range m.labels {
		if label < 0 || label >= shape[4] {
			return nil, fmt.Errorf("label outside class range")
		}
	}
	for i := range m.layers {
		l := &m.layers[i]
		l.in, l.out = int(shape[i+1]), int(shape[i+2])
		l.initialW, err = readFloats(file, l.in*l.out)
		if err != nil {
			return nil, err
		}
		l.initialB, err = readFloats(file, l.out)
		if err != nil {
			return nil, err
		}
		l.activation = make([]float32, batch*l.out)
		l.delta = make([]float32, batch*l.out)
	}
	m.reset()
	return m, nil
}

func (m *trainer) reset() {
	m.cursor, m.step = 0, 0
	for i := range m.layers {
		l := &m.layers[i]
		l.w, l.b = append([]float32(nil), l.initialW...), append([]float32(nil), l.initialB...)
		l.dw, l.db = make([]float32, len(l.w)), make([]float32, len(l.b))
		l.mw, l.mb = make([]float32, len(l.w)), make([]float32, len(l.b))
		l.vw, l.vb = make([]float32, len(l.w)), make([]float32, len(l.b))
	}
}

// Fixed contiguous output partitions preserve each dot product's reduction order.
func (m *trainer) partitions(count int, fn func(int, int)) {
	workers := min(m.workers, count)
	if workers == 1 {
		fn(0, count)
		return
	}
	var jobs sync.WaitGroup
	for i := range workers {
		start, end := i*count/workers, (i+1)*count/workers
		jobs.Go(func() { fn(start, end) })
	}
	jobs.Wait()
}

func (m *trainer) forward() {
	x := m.x[m.cursor*m.layers[0].in:]
	for i := range m.layers {
		l := &m.layers[i]
		m.partitions(m.batch, func(start, end int) {
			for row := start; row < end; row++ {
				for col := range l.out {
					var sum float32
					for k := range l.in {
						sum += float32(x[row*l.in+k] * l.w[k*l.out+col])
					}
					value := sum + l.b[col]
					if i < 2 {
						value = max(0, value)
					}
					l.activation[row*l.out+col] = value
				}
			}
		})
		x = l.activation
	}
}

func (m *trainer) loss() float32 {
	l := &m.layers[2]
	var loss float32
	for row := range m.batch {
		start := row * l.out
		label := int(m.labels[m.cursor+row])
		logits, delta := l.activation[start:start+l.out], l.delta[start:start+l.out]
		top := logits[0]
		for _, value := range logits[1:] {
			top = max(top, value)
		}
		var total float32
		for i, value := range logits {
			delta[i] = float32(math.Exp(float64(value - top)))
			total += delta[i]
		}
		loss += float32(math.Log(float64(total))) - (logits[label] - top)
		for i := range delta {
			delta[i] /= total
			if i == label {
				delta[i]--
			}
			delta[i] /= float32(m.batch)
		}
	}
	return loss / float32(m.batch)
}

func (m *trainer) backward() {
	for i := 2; i >= 0; i-- {
		l := &m.layers[i]
		var x []float32
		if i > 0 {
			x = m.layers[i-1].activation
		} else {
			x = m.x[m.cursor*l.in:]
		}
		m.partitions(l.in, func(start, end int) {
			for row := start; row < end; row++ {
				for col := range l.out {
					var sum float32
					for k := range m.batch {
						sum += float32(x[k*l.in+row] * l.delta[k*l.out+col])
					}
					l.dw[row*l.out+col] = sum
				}
			}
		})
		for col := range l.out {
			var sum float32
			for row := range m.batch {
				sum += l.delta[row*l.out+col]
			}
			l.db[col] = sum
		}
		if i > 0 {
			previous := &m.layers[i-1]
			m.partitions(m.batch, func(start, end int) {
				for row := start; row < end; row++ {
					for col := range l.in {
						var sum float32
						for k := range l.out {
							sum += float32(l.delta[row*l.out+k] * l.w[col*l.out+k])
						}
						if x[row*l.in+col] <= 0 {
							sum = 0
						}
						previous.delta[row*l.in+col] = sum
					}
				}
			})
		}
	}
}

func adam(params, gradients, first, second []float32, c1, c2 float32) {
	for i, g := range gradients {
		first[i] = float32(0.9*first[i]) + float32(0.1*g)
		second[i] = float32(0.999*second[i]) + float32(0.001*float32(g*g))
		params[i] -= 0.001 * (first[i] / c1) / (float32(math.Sqrt(float64(second[i]/c2))) + 1e-8)
	}
}

func (m *trainer) update() {
	m.step++
	c1, c2 := float32(1-math.Pow(0.9, float64(m.step))), float32(1-math.Pow(0.999, float64(m.step)))
	for i := range m.layers {
		l := &m.layers[i]
		adam(l.w, l.dw, l.mw, l.vw, c1, c2)
		adam(l.b, l.db, l.mb, l.vb, c1, c2)
	}
	m.cursor = (m.cursor + m.batch) % m.rows
}

func (m *trainer) train() float32 {
	m.forward()
	loss := m.loss()
	m.backward()
	m.update()
	return loss
}

func (m *trainer) export(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	for _, l := range m.layers {
		for _, values := range [][]float32{l.w, l.b, l.dw, l.db, l.mw, l.mb, l.vw, l.vb} {
			if err := binary.Write(f, binary.LittleEndian, values); err != nil {
				f.Close()
				return err
			}
		}
	}
	return f.Close()
}

func count(value string, minimum int) int {
	n, err := strconv.Atoi(value)
	if err != nil || n < minimum {
		panic("invalid count")
	}
	return n
}

func run() error {
	if len(os.Args) != 7 {
		return fmt.Errorf("usage: scalar-go workers fixture batch warmup steps output")
	}
	workers := count(os.Args[1], 1)
	runtime.GOMAXPROCS(workers)
	model, err := openTrainer(os.Args[2], count(os.Args[3], 1), workers)
	if err != nil {
		return err
	}
	for range count(os.Args[4], 0) {
		model.train()
	}
	model.reset()
	steps := count(os.Args[5], 1)
	start := time.Now()
	var loss float32
	for range steps {
		loss = model.train()
	}
	elapsed := time.Since(start).Nanoseconds()
	if os.Args[6] != "-" {
		if err := model.export(os.Args[6]); err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]any{"elapsed_ns": elapsed, "loss": loss})
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
