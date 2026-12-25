package synapse

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sync"
)

var (
	rngMu  sync.Mutex
	rngSrc = rand.New(rand.NewSource(42))
)

// Seed sets the global random seed used for weight initialization and shuffling.
func Seed(seed int64) {
	rngMu.Lock()
	defer rngMu.Unlock()
	rngSrc = rand.New(rand.NewSource(seed))
}

func randUniformTensor(rows, cols int, min, max float64) (*Tensor, error) {
	rngMu.Lock()
	defer rngMu.Unlock()
	return RandUniform(rows, cols, min, max, rngSrc)
}

func permIndices(n int) []int {
	rngMu.Lock()
	defer rngMu.Unlock()
	return rngSrc.Perm(n)
}

// LayerGrads holds parameter gradients for a single layer.
type LayerGrads struct {
	DW *Tensor
	DB *Tensor
}

// Layer represents a dense layer whose input width adapts to the incoming tensor.
type Layer struct {
	Units   int
	Act     Activation
	Weights *Tensor
	Biases  *Tensor

	lastInput *Tensor
	lastZ     *Tensor
}

// NewLayer creates a layer with only its output unit count.
func NewLayer(units int, act Activation) (*Layer, error) {
	if units <= 0 {
		return nil, fmt.Errorf("layer units must be positive, got %d", units)
	}
	if act.Fn == nil || act.Prime == nil {
		return nil, errors.New("layer activation functions cannot be nil")
	}
	return &Layer{
		Units:  units,
		Act:    act,
		Biases: mustNewTensor(1, units),
	}, nil
}

func (l *Layer) initBound(inFeatures int) float64 {
	if l.Act.Name == ReLU.Name {
		return math.Sqrt(6.0 / float64(inFeatures))
	}
	return math.Sqrt(3.0 / float64(inFeatures))
}

// Init initializes weights once the number of input features is known.
func (l *Layer) Init(inFeatures int) error {
	if l == nil {
		return errors.New("layer cannot be nil")
	}
	if inFeatures <= 0 {
		return fmt.Errorf("invalid input features count: %d", inFeatures)
	}
	if l.Weights != nil && l.Weights.Rows == inFeatures && l.Weights.Cols == l.Units {
		return nil
	}
	bound := l.initBound(inFeatures)
	w, err := randUniformTensor(inFeatures, l.Units, -bound, bound)
	if err != nil {
		return err
	}
	l.Weights = w
	if l.Biases == nil || l.Biases.Rows != 1 || l.Biases.Cols != l.Units {
		l.Biases = mustNewTensor(1, l.Units)
	}
	return nil
}

func (l *Layer) Forward(input *Tensor) (*Tensor, error) {
	if l == nil {
		return nil, errors.New("layer cannot be nil")
	}
	if input == nil {
		return nil, errors.New("input tensor cannot be nil")
	}
	if err := l.Init(input.Cols); err != nil {
		return nil, err
	}
	zDot, err := input.Dot(l.Weights)
	if err != nil {
		return nil, err
	}
	zBias, err := zDot.AddRowBias(l.Biases)
	if err != nil {
		return nil, err
	}
	out, err := zBias.Apply(l.Act.Fn)
	if err != nil {
		return nil, err
	}
	l.lastInput = input
	l.lastZ = zBias
	return out, nil
}

// Backward computes parameter gradients and returns the gradient wrt layer input.
func (l *Layer) Backward(dA *Tensor) (*Tensor, LayerGrads, error) {
	if l == nil {
		return nil, LayerGrads{}, errors.New("layer cannot be nil")
	}
	if l.lastInput == nil || l.lastZ == nil || l.Weights == nil {
		return nil, LayerGrads{}, errors.New("layer must run Forward before Backward")
	}
	dPrime, err := l.lastZ.Apply(l.Act.Prime)
	if err != nil {
		return nil, LayerGrads{}, err
	}
	dZ, err := dA.Mul(dPrime)
	if err != nil {
		return nil, LayerGrads{}, err
	}
	wT, err := l.Weights.Transpose()
	if err != nil {
		return nil, LayerGrads{}, err
	}
	dAPrev, err := dZ.Dot(wT)
	if err != nil {
		return nil, LayerGrads{}, err
	}
	inT, err := l.lastInput.Transpose()
	if err != nil {
		return nil, LayerGrads{}, err
	}
	dW, err := inT.Dot(dZ)
	if err != nil {
		return nil, LayerGrads{}, err
	}
	dB, err := dZ.SumRows()
	if err != nil {
		return nil, LayerGrads{}, err
	}
	return dAPrev, LayerGrads{
		DW: dW,
		DB: dB,
	}, nil
}