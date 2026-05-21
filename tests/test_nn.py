import random

from andregrad.nn import MLP


def test_mlp_parameter_count():
    random.seed(1)
    model = MLP(3, [4, 4, 1])

    assert len(model.parameters()) == 41


def test_tiny_training_step_reduces_loss():
    random.seed(1)
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]
    ys = [1.0, -1.0, -1.0, 1.0]
    model = MLP(3, [4, 4, 1])

    def loss_value():
        ypred = [model(x) for x in xs]
        return sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    initial = loss_value()
    for _ in range(20):
        loss = loss_value()
        model.zero_grad()
        loss.backward()
        for parameter in model.parameters():
            parameter.data += -0.05 * parameter.grad

    final = loss_value()
    assert final.data < initial.data
