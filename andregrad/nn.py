"""Tiny neural network primitives built on top of Value."""

from __future__ import annotations

import random
from typing import Iterable

from andregrad.engine import Value


class Module:
    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.grad = 0.0

    def parameters(self) -> list[Value]:
        return []


class Neuron(Module):
    def __init__(self, nin: int, nonlin: str | None = "tanh") -> None:
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: Iterable[float | Value]) -> Value:
        values = [xi if isinstance(xi, Value) else Value(xi) for xi in x]
        activation = sum((wi * xi for wi, xi in zip(self.w, values)), self.b)

        if self.nonlin == "tanh":
            return activation.tanh()
        if self.nonlin == "relu":
            return activation.relu()
        if self.nonlin is None or self.nonlin == "linear":
            return activation

        raise ValueError(f"unsupported nonlinearity: {self.nonlin}")

    def parameters(self) -> list[Value]:
        return self.w + [self.b]

    def __repr__(self) -> str:
        nonlin = self.nonlin or "linear"
        return f"{nonlin.capitalize()}Neuron({len(self.w)})"


class Layer(Module):
    def __init__(self, nin: int, nout: int, **kwargs: object) -> None:
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x: Iterable[float | Value]) -> Value | list[Value]:
        out = [neuron(x) for neuron in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self) -> list[Value]:
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]

    def __repr__(self) -> str:
        return f"Layer([{', '.join(str(neuron) for neuron in self.neurons)}])"


class MLP(Module):
    def __init__(self, nin: int, nouts: list[int], nonlin: str = "tanh") -> None:
        sizes = [nin] + nouts
        self.layers = [
            Layer(
                sizes[i],
                sizes[i + 1],
                nonlin=nonlin if i != len(nouts) - 1 else None,
            )
            for i in range(len(nouts))
        ]

    def __call__(self, x: Iterable[float | Value]) -> Value | list[Value]:
        out: Iterable[float | Value] | Value | list[Value] = x
        for layer in self.layers:
            out = layer(out if isinstance(out, list) else [out])
        return out

    def parameters(self) -> list[Value]:
        return [parameter for layer in self.layers for parameter in layer.parameters()]

    def __repr__(self) -> str:
        return f"MLP([{', '.join(str(layer) for layer in self.layers)}])"
