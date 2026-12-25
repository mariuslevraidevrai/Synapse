package main

import (
	"fmt"
	"log"
	"synapse"
)

func generateSequence(u0 float64, length int) []float64 {
	seq := make([]float64, length)
	seq[0] = u0
	for i := 0; i < length-1; i++ {
		seq[i+1] = 3*seq[i] - 4
	}
	return seq
}

func main() {
	synapse.Seed(42)

	seq := generateSequence(3, 8)
	const normScale = 100.0

	nSamples := len(seq) - 1
	xData := make([]float64, nSamples)
	yData := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		xData[i] = seq[i] / normScale
		yData[i] = seq[i+1] / normScale
	}

	x, err := synapse.NewTensorFromSlice(nSamples, 1, xData)
	if err != nil {
		log.Fatal(err)
	}
	y, err := synapse.NewTensorFromSlice(nSamples, 1, yData)
	if err != nil {
		log.Fatal(err)
	}

	l1, err := synapse.NewLayer(8, synapse.ReLU)
	if err != nil {
		log.Fatal(err)
	}
	l2, err := synapse.NewLayer(1, synapse.Linear)
	if err != nil {
		log.Fatal(err)
	}

	net, err := synapse.NewNeuralNetwork(0.03, synapse.MSE, synapse.NewAdam(0), l1, l2)
	if err != nil {
		log.Fatal(err)
	}

	if _, err := net.Fit(x, y, 1800, 600); err != nil {
		log.Fatal(err)
	}

	const modelPath = "recurrence_weights.json"
	if err := net.Save(modelPath); err != nil {
		log.Fatal(err)
	}

	loadedNet, err := synapse.Load(modelPath, synapse.NewAdam(0))
	if err != nil {
		log.Fatal(err)
	}

	preds, err := loadedNet.Predict(x)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("\nRecurrence predictions (u_k -> u_{k+1}):")
	for i := 0; i < nSamples; i++ {
		predVal := preds.At(i, 0) * normScale
		fmt.Printf("u_%d = %6.0f -> Pred u_%d = %8.2f (Actual: %6.0f)\n",
			i, seq[i], i+1, predVal, seq[i+1])
	}

	lastNorm, err := synapse.NewTensorFromSlice(1, 1, []float64{seq[len(seq)-1] / normScale})
	if err != nil {
		log.Fatal(err)
	}
	nextPredTensor, err := loadedNet.Predict(lastNorm)
	if err != nil {
		log.Fatal(err)
	}
	nextPred := nextPredTensor.At(0, 0) * normScale
	actualNext := 3*seq[len(seq)-1] - 4
	fmt.Printf("\nNext unseen term from u_%d (%.0f): Pred = %.2f (Actual = %.0f)\n",
		len(seq)-1, seq[len(seq)-1], nextPred, actualNext)
}