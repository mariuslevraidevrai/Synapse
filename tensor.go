package synapse

import (
	"errors"
	"fmt"
	"math/rand"
)

// Tensor represents a 2D matrix of dimensions Rows x Cols stored in row-major order.
type Tensor struct {
	Rows int
	Cols int
	Data []float64
}

// NewTensor creates a zero-initialized tensor of shape Rows x Cols.
func NewTensor(rows, cols int) (*Tensor, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid tensor dimensions: (%d, %d)", rows, cols)
	}
	return &Tensor{
		Rows: rows,
		Cols: cols,
		Data: make([]float64, rows*cols),
	}, nil
}

func mustNewTensor(rows, cols int) *Tensor {
	t, err := NewTensor(rows, cols)
	if err != nil {
		panic(err)
	}
	return t
}

// NewTensorFromSlice creates a tensor by copying data from an existing slice.
func NewTensorFromSlice(rows, cols int, data []float64) (*Tensor, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("invalid tensor dimensions: (%d, %d)", rows, cols)
	}
	if len(data) != rows*cols {
		return nil, fmt.Errorf("invalid data length: expected %d, got %d", rows*cols, len(data))
	}
	copied := make([]float64, len(data))
	copy(copied, data)
	return &Tensor{
		Rows: rows,
		Cols: cols,
		Data: copied,
	}, nil
}

// RandUniform creates a tensor filled with uniform random values in [min, max).
func RandUniform(rows, cols int, min, max float64, rng *rand.Rand) (*Tensor, error) {
	if rng == nil {
		return nil, errors.New("random generator cannot be nil")
	}
	t, err := NewTensor(rows, cols)
	if err != nil {
		return nil, err
	}
	for i := range t.Data {
		t.Data[i] = min + rng.Float64()*(max-min)
	}
	return t, nil
}

// Clone returns a deep copy of the tensor.
func (t *Tensor) Clone() *Tensor {
	if t == nil {
		return nil
	}
	out := mustNewTensor(t.Rows, t.Cols)
	copy(out.Data, t.Data)
	return out
}

func (t *Tensor) At(r, c int) float64 {
	return t.Data[r*t.Cols+c]
}

func (t *Tensor) Set(r, c int, v float64) {
	t.Data[r*t.Cols+c] = v
}

func checkSameShape(a, b *Tensor) error {
	if a == nil || b == nil {
		return errors.New("tensor cannot be nil")
	}
	if a.Rows != b.Rows || a.Cols != b.Cols {
		return fmt.Errorf("incompatible tensor shapes: (%d, %d) vs (%d, %d)", a.Rows, a.Cols, b.Rows, b.Cols)
	}
	return nil
}

// Dot computes the matrix product self (m x k) * other (k x n) -> (m x n).
func (t *Tensor) Dot(other *Tensor) (*Tensor, error) {
	if t == nil || other == nil {
		return nil, errors.New("tensor cannot be nil")
	}
	if t.Cols != other.Rows {
		return nil, fmt.Errorf("incompatible shapes for Dot: (%d, %d) x (%d, %d)", t.Rows, t.Cols, other.Rows, other.Cols)
	}
	out := mustNewTensor(t.Rows, other.Cols)
	for i := 0; i < t.Rows; i++ {
		for k := 0; k < t.Cols; k++ {
			a := t.At(i, k)
			for j := 0; j < other.Cols; j++ {
				out.Data[i*out.Cols+j] += a * other.At(k, j)
			}
		}
	}
	return out, nil
}

// Transpose returns the transposed tensor of shape (Cols x Rows).
func (t *Tensor) Transpose() (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor cannot be nil")
	}
	out := mustNewTensor(t.Cols, t.Rows)
	for i := 0; i < t.Rows; i++ {
		for j := 0; j < t.Cols; j++ {
			out.Set(j, i, t.At(i, j))
		}
	}
	return out, nil
}

// Add returns element-wise self + other for tensors of the same shape.
func (t *Tensor) Add(other *Tensor) (*Tensor, error) {
	if err := checkSameShape(t, other); err != nil {
		return nil, err
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i := range t.Data {
		out.Data[i] = t.Data[i] + other.Data[i]
	}
	return out, nil
}

// Sub returns element-wise self - other for tensors of the same shape.
func (t *Tensor) Sub(other *Tensor) (*Tensor, error) {
	if err := checkSameShape(t, other); err != nil {
		return nil, err
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i := range t.Data {
		out.Data[i] = t.Data[i] - other.Data[i]
	}
	return out, nil
}

// Mul returns the element-wise (Hadamard) product self * other.
func (t *Tensor) Mul(other *Tensor) (*Tensor, error) {
	if err := checkSameShape(t, other); err != nil {
		return nil, err
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i := range t.Data {
		out.Data[i] = t.Data[i] * other.Data[i]
	}
	return out, nil
}

// Scale multiplies every element by a scalar.
func (t *Tensor) Scale(s float64) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor cannot be nil")
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i := range t.Data {
		out.Data[i] = t.Data[i] * s
	}
	return out, nil
}

// AddRowBias adds a (1 x Cols) bias row vector to every row of the tensor.
func (t *Tensor) AddRowBias(bias *Tensor) (*Tensor, error) {
	if t == nil || bias == nil {
		return nil, errors.New("tensor and bias cannot be nil")
	}
	if bias.Rows != 1 || bias.Cols != t.Cols {
		return nil, fmt.Errorf("incompatible bias shape: expected (1, %d), got (%d, %d)", t.Cols, bias.Rows, bias.Cols)
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i := 0; i < t.Rows; i++ {
		for j := 0; j < t.Cols; j++ {
			out.Set(i, j, t.At(i, j)+bias.At(0, j))
		}
	}
	return out, nil
}

// SumRows sums across all rows to produce a (1 x Cols) row tensor.
func (t *Tensor) SumRows() (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor cannot be nil")
	}
	out := mustNewTensor(1, t.Cols)
	for i := 0; i < t.Rows; i++ {
		for j := 0; j < t.Cols; j++ {
			out.Data[j] += t.At(i, j)
		}
	}
	return out, nil
}

// Apply applies a scalar function element-wise across all entries.
func (t *Tensor) Apply(fn func(float64) float64) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor cannot be nil")
	}
	if fn == nil {
		return nil, errors.New("activation function cannot be nil")
	}
	out := mustNewTensor(t.Rows, t.Cols)
	for i, v := range t.Data {
		out.Data[i] = fn(v)
	}
	return out, nil
}