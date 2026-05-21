# andregrad

`andregrad` is a tiny scalar automatic differentiation engine and neural network library built from scratch for learning how neural network training works under the hood.

It follows the core idea from Andrej Karpathy's excellent [micrograd](https://github.com/karpathy/micrograd) project and lecture, but this repository is written as my own implementation and learning artifact.

## What It Implements

- A scalar `Value` object that tracks data, gradients, parents, and the operation that produced each node.
- Reverse-mode autodiff using topological sorting and the chain rule.
- Arithmetic operations: addition, subtraction, multiplication, division, powers, negation.
- Nonlinear operations: `tanh`, `relu`, `exp`, and `log`.
- Tiny neural network primitives: `Neuron`, `Layer`, and `MLP`.
- A manual gradient descent training demo on a toy binary classification dataset.
- Tests for finite-difference gradients, gradient accumulation, softmax/NLL gradients, and MLP training.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
python examples/train_tiny_classifier.py
```

If `pytest` is not installed, the no-dependency runner works too:

```bash
python tests/run_all.py
```

## Example

```python
from andregrad import Value

a = Value(-4.0)
b = Value(2.0)
g = ((a * b + b**3) - (a + b)) ** 2
g.backward()

print(g.data)
print(a.grad, b.grad)
```

## Training Loop

The essential neural network training loop is:

```python
ypred = [model(x) for x in xs]
loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

model.zero_grad()
loss.backward()

for parameter in model.parameters():
    parameter.data += -learning_rate * parameter.grad
```

## Attribution

This project is inspired by:

- Andrej Karpathy's [`micrograd`](https://github.com/karpathy/micrograd)
- Karpathy's lecture: "The spelled-out intro to neural networks and backpropagation: building micrograd"

The goal of this repository is educational: to rebuild the ideas from first principles, understand them deeply, and present the result as a portfolio-quality learning project.

## Portfolio Summary

Built a scalar reverse-mode autodiff engine from scratch, then layered a minimal neural network library on top. The project demonstrates how backpropagation, chain rule, topological graph traversal, gradient accumulation, and gradient descent come together to train a small MLP without using a deep learning framework.
