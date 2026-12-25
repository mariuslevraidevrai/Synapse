# Synapse

[![Go Version](https://img.shields.io/badge/Go-1.22%2B-00ADD8?style=flat-square&logo=go)](https://go.dev/)
[![Release](https://img.shields.io/badge/version-v0.1.0-blue?style=flat-square)](https://github.com/mariuslevraidevrai/synapse/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen?style=flat-square)](go.mod)

**Synapse** is a fast, lightweight neural network library written in Go with zero external dependencies. It is designed for clarity, modularity, and fast experimentation on mathematical and logic tasks.

## Features

* **2D Tensors (`Tensor`)**: Row-major matrix operations including `Dot`, `Transpose`, `Add`, `Sub`, `Mul`, `Scale`, `AddRowBias`, `SumRows`, and `Clone`.
* **Dynamic Dense Layers (`Layer`)**: Define layers with `NewLayer(units, act)` without hardcoding input sizes. Input dimensions are inferred automatically on the first forward pass, with weight initialization adapted to the activation (**He** for `ReLU`, **Xavier** for `Sigmoid`, `Tanh`, and `Linear`).
* **Activations & Losses**: Built-in `Sigmoid`, `ReLU`, `Tanh`, `Linear`, and row-wise numerically stable `Softmax`, paired with `MSE`, `BCE`, and `CrossEntropy`.
* **Optimizers**: `SGD`, `Momentum`, and `Adam`, supporting dynamic learning rate updates via `SetLR`.
* **Training Loops**: `Train`, `Fit`, and `FitBatched` (with mini-batching and per-epoch shuffling).
* **Global Seeding**: Deterministic initialization and shuffling via `synapse.Seed(seed)`.
* **Model Persistence**: Save and reload network configuration, weights, and biases in JSON via `Save` and `Load`.
* **Explicit Error Handling**: Constructors, tensor operations, training loops, and file I/O return explicit `error` values.

## Project Structure

```text
├── go.mod
├── tensor.go
├── activation.go
├── layer.go
├── loss.go
├── optimizer.go
├── network.go
├── LICENSE
└── examples/
    ├── xor/
    │   └── xor.go
    ├── sequences/
    │   └── sequences.go
    └── basic/
        └── basic.go
```

## Quick Start

```go
package main

import (
	"fmt"
	"log"
	"synapse"
)

func main() {
	synapse.Seed(42)

	x, err := synapse.NewTensorFromSlice(4, 2, []float64{
		0, 0,
		0, 1,
		1, 0,
		1, 1,
	})
	if err != nil {
		log.Fatal(err)
	}

	y, err := synapse.NewTensorFromSlice(4, 1, []float64{
		0,
		1,
		1,
		0,
	})
	if err != nil {
		log.Fatal(err)
	}

	l1, err := synapse.NewLayer(6, synapse.Tanh)
	if err != nil {
		log.Fatal(err)
	}
	l2, err := synapse.NewLayer(1, synapse.Sigmoid)
	if err != nil {
		log.Fatal(err)
	}

	net, err := synapse.NewNeuralNetwork(0.05, synapse.BCE, synapse.NewAdam(0), l1, l2)
	if err != nil {
		log.Fatal(err)
	}

	if _, err := net.Fit(x, y, 3000, 1000); err != nil {
		log.Fatal(err)
	}

	if err := net.Save("xor_weights.json"); err != nil {
		log.Fatal(err)
	}

	loaded, err := synapse.Load("xor_weights.json", synapse.NewAdam(0))
	if err != nil {
		log.Fatal(err)
	}

	preds, err := loaded.Predict(x)
	if err != nil {
		log.Fatal(err)
	}

	for i := 0; i < x.Rows; i++ {
		fmt.Printf("[%.0f, %.0f] -> %.4f (target: %.0f)\n",
			x.At(i, 0), x.At(i, 1), preds.At(i, 0), y.At(i, 0))
	}
}
```

## Running Examples and Tests

```bash
go run examples/xor/xor.go
go run examples/sequences/sequences.go
go run examples/basic/basic.go
go test ./...
```

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.