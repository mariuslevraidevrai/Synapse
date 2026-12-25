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

	preds, err := net.Predict(x)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("\nXOR predictions:")
	for i := 0; i < x.Rows; i++ {
		fmt.Printf("[%.0f, %.0f] -> pred: %.4f (target: %.0f)\n",
			x.At(i, 0), x.At(i, 1), preds.At(i, 0), y.At(i, 0))
	}
}