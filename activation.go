package synapse

import (
	"errors"
	"math"
)

// Activation pairs an activation function with its derivative.
type Activation struct {
	Name  string
	Fn    func(float64) float64
	Prime func(float64) float64
}

func sigmoidFn(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

var (
	Sigmoid = Activation{
		Name: "sigmoid",
		Fn:   sigmoidFn,
		Prime: func(x float64) float64 {
			s := sigmoidFn(x)
			return s * (1.0 - s)
		},
	}

	ReLU = Activation{
		Name: "relu",
		Fn: func(x float64) float64 {
			if x > 0 {
				return x
			}
			return 0
		},
		Prime: func(x float64) float64 {
			if x > 0 {
				return 1
			}
			return 0
		},
	}

	Tanh = Activation{
		Name: "tanh",
		Fn: func(x float64) float64 {
			return math.Tanh(x)
		},
		Prime: func(x float64) float64 {
			t := math.Tanh(x)
			return 1.0 - t*t
		},
	}

	Linear = Activation{
		Name: "linear",
		Fn: func(x float64) float64 {
			return x
		},
		Prime: func(x float64) float64 {
			return 1
		},
	}
)

func activationByName(name string) Activation {
	switch name {
	case "sigmoid":
		return Sigmoid
	case "relu":
		return ReLU
	case "tanh":
		return Tanh
	default:
		return Linear
	}
}

// Softmax applies row-wise softmax with numerical stability (subtracting row max).
func Softmax(z *Tensor) (*Tensor, error) {
	if z == nil {
		return nil, errors.New("softmax input tensor cannot be nil")
	}
	out := mustNewTensor(z.Rows, z.Cols)
	for r := 0; r < z.Rows; r++ {
		maxVal := z.At(r, 0)
		for c := 1; c < z.Cols; c++ {
			if v := z.At(r, c); v > maxVal {
				maxVal = v
			}
		}
		var sum float64
		for c := 0; c < z.Cols; c++ {
			e := math.Exp(z.At(r, c) - maxVal)
			out.Set(r, c, e)
			sum += e
		}
		if sum == 0 {
			sum = 1
		}
		for c := 0; c < z.Cols; c++ {
			out.Set(r, c, out.At(r, c)/sum)
		}
	}
	return out, nil
}