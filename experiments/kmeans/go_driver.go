package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"time"
)

type problem struct {
	n, d, k         int
	points, initial []float64
}

func openProblem(path string) (problem, error) {
	var p problem
	file, err := os.Open(path)
	if err != nil {
		return p, err
	}
	defer file.Close()
	var shape [3]int32
	if err = binary.Read(file, binary.LittleEndian, &shape); err != nil {
		return p, err
	}
	p.n, p.d, p.k = int(shape[0]), int(shape[1]), int(shape[2])
	if p.n <= 0 || p.k <= 0 || p.d <= 0 || p.d%4 != 0 {
		return p, fmt.Errorf("invalid k-means fixture")
	}
	p.points, p.initial = make([]float64, p.n*p.d), make([]float64, p.k*p.d)
	if err = binary.Read(file, binary.LittleEndian, p.points); err != nil {
		return p, err
	}
	return p, binary.Read(file, binary.LittleEndian, p.initial)
}

func scalarDistance(a, b []float64) float64 {
	total := 0.0
	for i, x := range a {
		delta := x - b[i]
		total += float64(delta * delta)
	}
	return total
}

func unrolledDistance(a, b []float64) float64 {
	var x0, x1, x2, x3 float64
	for i := 0; i < len(a); i += 4 {
		d0, d1, d2, d3 := a[i]-b[i], a[i+1]-b[i+1], a[i+2]-b[i+2], a[i+3]-b[i+3]
		x0 += float64(d0 * d0)
		x1 += float64(d1 * d1)
		x2 += float64(d2 * d2)
		x3 += float64(d3 * d3)
	}
	return (x0 + x1) + (x2 + x3)
}

func train(p problem, iterations int, unroll bool) (int64, []float64, []int32) {
	centers := append([]float64(nil), p.initial...)
	labels := make([]int32, p.n)
	start := time.Now()
	for range iterations {
		sums, counts := make([]float64, p.k*p.d), make([]int, p.k)
		for i := range p.n {
			point := p.points[i*p.d : (i+1)*p.d]
			best, closest := 0, math.Inf(1)
			for j := range p.k {
				center := centers[j*p.d : (j+1)*p.d]
				var candidate float64
				if unroll {
					candidate = unrolledDistance(point, center)
				} else {
					candidate = scalarDistance(point, center)
				}
				if candidate < closest {
					best, closest = j, candidate
				}
			}
			labels[i] = int32(best)
			counts[best]++
			for d, value := range point {
				sums[best*p.d+d] += value
			}
		}
		for j, count := range counts {
			if count > 0 {
				for d := range p.d {
					centers[j*p.d+d] = sums[j*p.d+d] / float64(count)
				}
			}
		}
	}
	return time.Since(start).Nanoseconds(), centers, labels
}

func run() error {
	if len(os.Args) != 6 {
		return fmt.Errorf("usage: kmeans-go fixture state iterations warmup scalar|unroll")
	}
	p, err := openProblem(os.Args[1])
	if err != nil {
		return err
	}
	iterations, err := strconv.Atoi(os.Args[3])
	if err != nil || iterations < 1 {
		return fmt.Errorf("invalid iteration count")
	}
	warmup, err := strconv.Atoi(os.Args[4])
	if err != nil || warmup < 0 {
		return fmt.Errorf("invalid warm-up")
	}
	unroll := false
	switch os.Args[5] {
	case "scalar":
	case "unroll":
		unroll = true
	default:
		return fmt.Errorf("unknown distance mode")
	}
	train(p, warmup, unroll)
	elapsed, centers, labels := train(p, iterations, unroll)
	state, err := os.Create(os.Args[2])
	if err != nil {
		return err
	}
	if err = binary.Write(state, binary.LittleEndian, centers); err == nil {
		err = binary.Write(state, binary.LittleEndian, labels)
	}
	closeErr := state.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]int64{"elapsed_ns": elapsed})
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
