package synapse

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
)

// Network groups layers with a loss function and an optimizer.
type Network struct {
	Layers []*Layer
	Loss   Loss
	Opt    Optimizer
	LR     float64
}

func NewNeuralNetwork(lr float64, loss Loss, opt Optimizer, layers ...*Layer) (*Network, error) {
	if lr <= 0 {
		return nil, fmt.Errorf("learning rate must be positive, got %v", lr)
	}
	if loss == nil {
		return nil, errors.New("loss function cannot be nil")
	}
	if opt == nil {
		return nil, errors.New("optimizer cannot be nil")
	}
	if len(layers) == 0 {
		return nil, errors.New("network requires at least one layer")
	}
	for i, l := range layers {
		if l == nil {
			return nil, fmt.Errorf("layer %d cannot be nil", i)
		}
	}

	n := &Network{
		Layers: layers,
		Loss:   loss,
		Opt:    opt,
		LR:     lr,
	}
	n.SetLR(lr)
	return n, nil
}

func (n *Network) SetLR(lr float64) {
	n.LR = lr
	if n.Opt != nil {
		if cfg, ok := n.Opt.(lrConfigurable); ok {
			cfg.SetLR(lr)
		}
	}
}

func (n *Network) Predict(input *Tensor) (*Tensor, error) {
	if n == nil {
		return nil, errors.New("network cannot be nil")
	}
	if input == nil {
		return nil, errors.New("input tensor cannot be nil")
	}
	curr := input
	for i, layer := range n.Layers {
		next, err := layer.Forward(curr)
		if err != nil {
			return nil, fmt.Errorf("layer %d forward failed: %w", i, err)
		}
		curr = next
	}
	return curr, nil
}

// Train runs one forward and backward pass and returns the loss value.
func (n *Network) Train(x, y *Tensor) (float64, error) {
	if n == nil {
		return 0, errors.New("network cannot be nil")
	}
	if x == nil || y == nil {
		return 0, errors.New("input and target tensors cannot be nil")
	}
	if x.Rows != y.Rows {
		return 0, fmt.Errorf("sample count mismatch: x has %d rows, y has %d rows", x.Rows, y.Rows)
	}

	pred, err := n.Predict(x)
	if err != nil {
		return 0, err
	}
	loss, err := n.Loss.Compute(pred, y)
	if err != nil {
		return 0, err
	}
	grad, err := n.Loss.Grad(pred, y)
	if err != nil {
		return 0, err
	}

	grads := make([]LayerGrads, len(n.Layers))
	for i := len(n.Layers) - 1; i >= 0; i-- {
		prevGrad, lg, err := n.Layers[i].Backward(grad)
		if err != nil {
			return 0, fmt.Errorf("layer %d backward failed: %w", i, err)
		}
		grads[i] = lg
		grad = prevGrad
	}

	if err := n.Opt.Step(n.Layers, grads); err != nil {
		return 0, err
	}
	return loss, nil
}

func takeRows(t *Tensor, rows []int) (*Tensor, error) {
	out, err := NewTensor(len(rows), t.Cols)
	if err != nil {
		return nil, err
	}
	for rIdx, srcRow := range rows {
		for c := 0; c < t.Cols; c++ {
			out.Set(rIdx, c, t.At(srcRow, c))
		}
	}
	return out, nil
}

// FitBatched trains the network using mini-batches with per-epoch shuffling.
func (n *Network) FitBatched(x, y *Tensor, epochs, batchSize, logEvery int) ([]float64, error) {
	if n == nil {
		return nil, errors.New("network cannot be nil")
	}
	if x == nil || y == nil {
		return nil, errors.New("input and target tensors cannot be nil")
	}
	if x.Rows != y.Rows {
		return nil, fmt.Errorf("sample count mismatch: x has %d rows, y has %d rows", x.Rows, y.Rows)
	}
	if epochs <= 0 {
		return nil, fmt.Errorf("epochs must be positive, got %d", epochs)
	}
	if x.Rows == 0 {
		return nil, errors.New("dataset cannot be empty")
	}
	if batchSize <= 0 || batchSize > x.Rows {
		batchSize = x.Rows
	}

	history := make([]float64, 0, epochs)
	for epoch := 1; epoch <= epochs; epoch++ {
		order := permIndices(x.Rows)
		var epochLoss float64
		var batches int

		for start := 0; start < x.Rows; start += batchSize {
			end := start + batchSize
			if end > x.Rows {
				end = x.Rows
			}
			idx := order[start:end]
			bx, err := takeRows(x, idx)
			if err != nil {
				return nil, err
			}
			by, err := takeRows(y, idx)
			if err != nil {
				return nil, err
			}
			stepLoss, err := n.Train(bx, by)
			if err != nil {
				return nil, fmt.Errorf("epoch %d failed: %w", epoch, err)
			}
			epochLoss += stepLoss
			batches++
		}

		avgLoss := epochLoss / float64(batches)
		history = append(history, avgLoss)
		if logEvery > 0 && (epoch%logEvery == 0 || epoch == 1 || epoch == epochs) {
			fmt.Printf("Epoch %4d/%d | Loss: %.6f\n", epoch, epochs, avgLoss)
		}
	}
	return history, nil
}

// Fit runs a full training loop over all rows per epoch.
func (n *Network) Fit(x, y *Tensor, epochs int, logEvery int) ([]float64, error) {
	if x == nil {
		return nil, errors.New("input tensor cannot be nil")
	}
	return n.FitBatched(x, y, epochs, x.Rows, logEvery)
}

type savedLayer struct {
	Units      int     `json:"units"`
	Activation string  `json:"activation"`
	Weights    *Tensor `json:"weights"`
	Biases     *Tensor `json:"biases"`
}

type savedNetwork struct {
	LR     float64      `json:"lr"`
	Loss   string       `json:"loss"`
	Layers []savedLayer `json:"layers"`
}

func lossName(l Loss) string {
	switch l.(type) {
	case BCELoss:
		return "bce"
	case CrossEntropyLoss:
		return "cross_entropy"
	default:
		return "mse"
	}
}

func lossByName(name string) Loss {
	switch name {
	case "bce":
		return BCE
	case "cross_entropy":
		return CrossEntropy
	default:
		return MSE
	}
}

// Save writes the network configuration, weights, and biases to a JSON file.
func (n *Network) Save(path string) error {
	if n == nil {
		return errors.New("network cannot be nil")
	}
	if path == "" {
		return errors.New("file path cannot be empty")
	}

	snap := savedNetwork{
		LR:     n.LR,
		Loss:   lossName(n.Loss),
		Layers: make([]savedLayer, len(n.Layers)),
	}
	for i, l := range n.Layers {
		if l == nil {
			return fmt.Errorf("layer %d cannot be nil", i)
		}
		if l.Weights == nil || l.Biases == nil {
			return fmt.Errorf("layer %d weights or biases are not initialized", i)
		}
		actName := l.Act.Name
		if actName == "" {
			actName = Linear.Name
		}
		snap.Layers[i] = savedLayer{
			Units:      l.Units,
			Activation: actName,
			Weights:    l.Weights.Clone(),
			Biases:     l.Biases.Clone(),
		}
	}

	data, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal network: %w", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("failed to write weights file: %w", err)
	}
	return nil
}

// Load reads a saved network configuration and weights from a JSON file using the given optimizer.
func Load(path string, opt Optimizer) (*Network, error) {
	if path == "" {
		return nil, errors.New("file path cannot be empty")
	}
	if opt == nil {
		return nil, errors.New("optimizer cannot be nil")
	}

	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read weights file: %w", err)
	}

	var snap savedNetwork
	if err := json.Unmarshal(raw, &snap); err != nil {
		return nil, fmt.Errorf("failed to parse weights file: %w", err)
	}
	if len(snap.Layers) == 0 {
		return nil, errors.New("saved network contains no layers")
	}

	lr := snap.LR
	if lr <= 0 {
		lr = 0.01
	}

	layers := make([]*Layer, len(snap.Layers))
	for i, sl := range snap.Layers {
		layer, err := NewLayer(sl.Units, activationByName(sl.Activation))
		if err != nil {
			return nil, err
		}
		if sl.Weights == nil || sl.Biases == nil {
			return nil, fmt.Errorf("layer %d missing weights or biases", i)
		}
		if sl.Weights.Cols != sl.Units || sl.Biases.Rows != 1 || sl.Biases.Cols != sl.Units {
			return nil, fmt.Errorf("layer %d has invalid weight or bias dimensions", i)
		}
		layer.Weights = sl.Weights.Clone()
		layer.Biases = sl.Biases.Clone()
		layers[i] = layer
	}

	return NewNeuralNetwork(lr, lossByName(snap.Loss), opt, layers...)
}