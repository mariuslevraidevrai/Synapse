package synapse

import (
	"errors"
	"fmt"
	"math"
)

// Optimizer updates layer parameters given computed gradients.
type Optimizer interface {
	Step(layers []*Layer, grads []LayerGrads) error
}

type lrConfigurable interface {
	SetLR(lr float64)
}

func validateStepArgs(layers []*Layer, grads []LayerGrads) error {
	if len(layers) == 0 {
		return errors.New("network has no layers")
	}
	if len(layers) != len(grads) {
		return fmt.Errorf("layers count (%d) does not match gradients count (%d)", len(layers), len(grads))
	}
	for i, layer := range layers {
		if layer == nil || layer.Weights == nil || layer.Biases == nil {
			return fmt.Errorf("layer %d is not initialized", i)
		}
		if grads[i].DW == nil || grads[i].DB == nil {
			return fmt.Errorf("gradients for layer %d are nil", i)
		}
	}
	return nil
}

type SGDOptimizer struct {
	LR float64
}

func NewSGD(lr float64) *SGDOptimizer {
	return &SGDOptimizer{LR: lr}
}

func (o *SGDOptimizer) SetLR(lr float64) { o.LR = lr }

func (o *SGDOptimizer) Step(layers []*Layer, grads []LayerGrads) error {
	if err := validateStepArgs(layers, grads); err != nil {
		return err
	}
	for i, layer := range layers {
		dwStep, err := grads[i].DW.Scale(o.LR)
		if err != nil {
			return err
		}
		wNext, err := layer.Weights.Sub(dwStep)
		if err != nil {
			return err
		}
		dbStep, err := grads[i].DB.Scale(o.LR)
		if err != nil {
			return err
		}
		bNext, err := layer.Biases.Sub(dbStep)
		if err != nil {
			return err
		}
		layer.Weights = wNext
		layer.Biases = bNext
	}
	return nil
}

type MomentumOptimizer struct {
	LR   float64
	Beta float64

	vW []*Tensor
	vB []*Tensor
}

func NewMomentum(lr, beta float64) *MomentumOptimizer {
	return &MomentumOptimizer{LR: lr, Beta: beta}
}

func (o *MomentumOptimizer) SetLR(lr float64) { o.LR = lr }

func (o *MomentumOptimizer) ensureState(layers []*Layer) {
	if len(o.vW) == len(layers) {
		return
	}
	o.vW = make([]*Tensor, len(layers))
	o.vB = make([]*Tensor, len(layers))
	for i, l := range layers {
		o.vW[i] = mustNewTensor(l.Weights.Rows, l.Weights.Cols)
		o.vB[i] = mustNewTensor(l.Biases.Rows, l.Biases.Cols)
	}
}

func (o *MomentumOptimizer) Step(layers []*Layer, grads []LayerGrads) error {
	if err := validateStepArgs(layers, grads); err != nil {
		return err
	}
	o.ensureState(layers)
	for i, layer := range layers {
		vwScaled, err := o.vW[i].Scale(o.Beta)
		if err != nil {
			return err
		}
		dwScaled, err := grads[i].DW.Scale(o.LR)
		if err != nil {
			return err
		}
		vWNext, err := vwScaled.Add(dwScaled)
		if err != nil {
			return err
		}
		wNext, err := layer.Weights.Sub(vWNext)
		if err != nil {
			return err
		}

		vbScaled, err := o.vB[i].Scale(o.Beta)
		if err != nil {
			return err
		}
		dbScaled, err := grads[i].DB.Scale(o.LR)
		if err != nil {
			return err
		}
		vBNext, err := vbScaled.Add(dbScaled)
		if err != nil {
			return err
		}
		bNext, err := layer.Biases.Sub(vBNext)
		if err != nil {
			return err
		}

		o.vW[i] = vWNext
		o.vB[i] = vBNext
		layer.Weights = wNext
		layer.Biases = bNext
	}
	return nil
}

type AdamOptimizer struct {
	LR    float64
	Beta1 float64
	Beta2 float64
	Eps   float64

	step int
	mW   []*Tensor
	vW   []*Tensor
	mB   []*Tensor
	vB   []*Tensor
}

func NewAdam(lr float64) *AdamOptimizer {
	return &AdamOptimizer{
		LR:    lr,
		Beta1: 0.9,
		Beta2: 0.999,
		Eps:   1e-8,
	}
}

func (o *AdamOptimizer) SetLR(lr float64) { o.LR = lr }

func (o *AdamOptimizer) ensureState(layers []*Layer) {
	if len(o.mW) == len(layers) {
		return
	}
	o.mW = make([]*Tensor, len(layers))
	o.vW = make([]*Tensor, len(layers))
	o.mB = make([]*Tensor, len(layers))
	o.vB = make([]*Tensor, len(layers))
	for i, l := range layers {
		o.mW[i] = mustNewTensor(l.Weights.Rows, l.Weights.Cols)
		o.vW[i] = mustNewTensor(l.Weights.Rows, l.Weights.Cols)
		o.mB[i] = mustNewTensor(l.Biases.Rows, l.Biases.Cols)
		o.vB[i] = mustNewTensor(l.Biases.Rows, l.Biases.Cols)
	}
}

func adamUpdate(param, grad, m, v *Tensor, lr, b1, b2, bc1, bc2, eps float64) (*Tensor, *Tensor, *Tensor, error) {
	mScaled, err := m.Scale(b1)
	if err != nil {
		return nil, nil, nil, err
	}
	gScaled, err := grad.Scale(1.0 - b1)
	if err != nil {
		return nil, nil, nil, err
	}
	mNext, err := mScaled.Add(gScaled)
	if err != nil {
		return nil, nil, nil, err
	}

	gSq, err := grad.Mul(grad)
	if err != nil {
		return nil, nil, nil, err
	}
	vScaled, err := v.Scale(b2)
	if err != nil {
		return nil, nil, nil, err
	}
	gSqScaled, err := gSq.Scale(1.0 - b2)
	if err != nil {
		return nil, nil, nil, err
	}
	vNext, err := vScaled.Add(gSqScaled)
	if err != nil {
		return nil, nil, nil, err
	}

	mHat, err := mNext.Scale(1.0 / bc1)
	if err != nil {
		return nil, nil, nil, err
	}
	vHat, err := vNext.Scale(1.0 / bc2)
	if err != nil {
		return nil, nil, nil, err
	}

	step := mustNewTensor(mHat.Rows, mHat.Cols)
	for j := range step.Data {
		step.Data[j] = lr * mHat.Data[j] / (math.Sqrt(vHat.Data[j]) + eps)
	}
	pNext, err := param.Sub(step)
	if err != nil {
		return nil, nil, nil, err
	}
	return pNext, mNext, vNext, nil
}

func (o *AdamOptimizer) Step(layers []*Layer, grads []LayerGrads) error {
	if err := validateStepArgs(layers, grads); err != nil {
		return err
	}
	o.ensureState(layers)
	o.step++

	bc1 := 1.0 - math.Pow(o.Beta1, float64(o.step))
	bc2 := 1.0 - math.Pow(o.Beta2, float64(o.step))

	for i, layer := range layers {
		wNext, mwNext, vwNext, err := adamUpdate(
			layer.Weights, grads[i].DW, o.mW[i], o.vW[i],
			o.LR, o.Beta1, o.Beta2, bc1, bc2, o.Eps,
		)
		if err != nil {
			return err
		}
		bNext, mbNext, vbNext, err := adamUpdate(
			layer.Biases, grads[i].DB, o.mB[i], o.vB[i],
			o.LR, o.Beta1, o.Beta2, bc1, bc2, o.Eps,
		)
		if err != nil {
			return err
		}
		layer.Weights = wNext
		o.mW[i] = mwNext
		o.vW[i] = vwNext
		layer.Biases = bNext
		o.mB[i] = mbNext
		o.vB[i] = vbNext
	}
	return nil
}