package synapse

import (
	"errors"
	"math"
)

const probEps = 1e-12

// Loss defines a loss function and its derivative wrt predictions.
type Loss interface {
	Compute(pred, target *Tensor) (float64, error)
	Grad(pred, target *Tensor) (*Tensor, error)
}

type MSELoss struct{}

var MSE Loss = MSELoss{}

func (MSELoss) Compute(pred, target *Tensor) (float64, error) {
	if err := checkSameShape(pred, target); err != nil {
		return 0, err
	}
	diff, err := pred.Sub(target)
	if err != nil {
		return 0, err
	}
	var sumSq float64
	for _, v := range diff.Data {
		sumSq += v * v
	}
	return sumSq / float64(len(diff.Data)), nil
}

func (MSELoss) Grad(pred, target *Tensor) (*Tensor, error) {
	if err := checkSameShape(pred, target); err != nil {
		return nil, err
	}
	diff, err := pred.Sub(target)
	if err != nil {
		return nil, err
	}
	return diff.Scale(2.0 / float64(pred.Rows))
}

type BCELoss struct{}

var BCE Loss = BCELoss{}

func clamp01(v float64) float64 {
	if v < probEps {
		return probEps
	}
	if v > 1.0-probEps {
		return 1.0 - probEps
	}
	return v
}

func (BCELoss) Compute(pred, target *Tensor) (float64, error) {
	if err := checkSameShape(pred, target); err != nil {
		return 0, err
	}
	var total float64
	for i := range pred.Data {
		p := clamp01(pred.Data[i])
		y := target.Data[i]
		total += -(y*math.Log(p) + (1.0-y)*math.Log(1.0-p))
	}
	return total / float64(len(pred.Data)), nil
}

func (BCELoss) Grad(pred, target *Tensor) (*Tensor, error) {
	if err := checkSameShape(pred, target); err != nil {
		return nil, err
	}
	out := mustNewTensor(pred.Rows, pred.Cols)
	n := float64(pred.Rows)
	for i := range pred.Data {
		p := clamp01(pred.Data[i])
		y := target.Data[i]
		out.Data[i] = ((p - y) / (p * (1.0 - p))) / n
	}
	return out, nil
}

type CrossEntropyLoss struct{}

var CrossEntropy Loss = CrossEntropyLoss{}

func safeProb(v float64) float64 {
	if v < probEps {
		return probEps
	}
	return v
}

func (CrossEntropyLoss) Compute(pred, target *Tensor) (float64, error) {
	if err := checkSameShape(pred, target); err != nil {
		return 0, err
	}
	var total float64
	for i := range pred.Data {
		total += -target.Data[i] * math.Log(safeProb(pred.Data[i]))
	}
	return total / float64(pred.Rows), nil
}

func (CrossEntropyLoss) Grad(pred, target *Tensor) (*Tensor, error) {
	if err := checkSameShape(pred, target); err != nil {
		return nil, err
	}
	if pred == nil {
		return nil, errors.New("prediction tensor cannot be nil")
	}
	out := mustNewTensor(pred.Rows, pred.Cols)
	n := float64(pred.Rows)
	for i := range pred.Data {
		out.Data[i] = (-target.Data[i] / safeProb(pred.Data[i])) / n
	}
	return out, nil
}