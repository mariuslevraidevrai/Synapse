package main

import (
	"fmt"
	"log"
	"synapse"
)

func main() {
	synapse.Seed(42)

	const (
		trainSamples = 300
		testSamples  = 50
		normScale    = 100.0
	)

	xTrainData := make([]float64, trainSamples*2)
	yTrainData := make([]float64, trainSamples*4)

	for i := 0; i < trainSamples; i++ {
		x1 := float64(i%30) + 1.0
		x2 := float64((i/30)+1) * 2.0

		xTrainData[i*2+0] = x1 / normScale
		xTrainData[i*2+1] = x2 / normScale

		yTrainData[i*4+0] = (2.0 * x1) / normScale
		yTrainData[i*4+1] = (2.0 * x2) / normScale
		yTrainData[i*4+2] = (x1 + x2) / normScale
		yTrainData[i*4+3] = (2.0 * (x1 + x2)) / normScale
	}

	xTrain, err := synapse.NewTensorFromSlice(trainSamples, 2, xTrainData)
	if err != nil {
		log.Fatal(err)
	}
	yTrain, err := synapse.NewTensorFromSlice(trainSamples, 4, yTrainData)
	if err != nil {
		log.Fatal(err)
	}

	xTestRaw := make([][2]float64, testSamples)
	xTestData := make([]float64, testSamples*2)
	yTestData := make([]float64, testSamples*4)

	for i := 0; i < testSamples; i++ {
		x1 := 35.0 + float64(i)
		x2 := 10.0 + float64(i%15)
		xTestRaw[i] = [2]float64{x1, x2}

		xTestData[i*2+0] = x1 / normScale
		xTestData[i*2+1] = x2 / normScale

		yTestData[i*4+0] = (2.0 * x1) / normScale
		yTestData[i*4+1] = (2.0 * x2) / normScale
		yTestData[i*4+2] = (x1 + x2) / normScale
		yTestData[i*4+3] = (2.0 * (x1 + x2)) / normScale
	}

	xTest, err := synapse.NewTensorFromSlice(testSamples, 2, xTestData)
	if err != nil {
		log.Fatal(err)
	}
	yTest, err := synapse.NewTensorFromSlice(testSamples, 4, yTestData)
	if err != nil {
		log.Fatal(err)
	}

	l1, err := synapse.NewLayer(8, synapse.ReLU)
	if err != nil {
		log.Fatal(err)
	}
	l2, err := synapse.NewLayer(4, synapse.Linear)
	if err != nil {
		log.Fatal(err)
	}

	net, err := synapse.NewNeuralNetwork(0.01, synapse.MSE, synapse.NewAdam(0), l1, l2)
	if err != nil {
		log.Fatal(err)
	}

	if _, err := net.FitBatched(xTrain, yTrain, 300, 32, 100); err != nil {
		log.Fatal(err)
	}

	preds, err := net.Predict(xTest)
	if err != nil {
		log.Fatal(err)
	}

	testLoss, err := synapse.MSE.Compute(preds, yTest)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nTest MSE (normalized): %.8f\n\n", testLoss)

	for i := 0; i < 5; i++ {
		x1, x2 := xTestRaw[i][0], xTestRaw[i][1]
		p0 := preds.At(i, 0) * normScale
		p1 := preds.At(i, 1) * normScale
		p2 := preds.At(i, 2) * normScale
		p3 := preds.At(i, 3) * normScale

		fmt.Printf("In [%.0f, %.0f] -> Pred [%.2f, %.2f, %.2f, %.2f] | Expected [%.0f, %.0f, %.0f, %.0f]\n",
			x1, x2, p0, p1, p2, p3, 2*x1, 2*x2, x1+x2, 2*(x1+x2))
	}
}