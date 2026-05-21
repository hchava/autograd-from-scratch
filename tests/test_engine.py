import math

from andregrad.engine import Value


def finite_difference(fn, values, index, h=1e-6):
    left = list(values)
    right = list(values)
    left[index] -= h
    right[index] += h
    return (fn(*right) - fn(*left)) / (2 * h)


def test_scalar_expression_matches_finite_difference():
    def raw(a, b):
        c = a + b
        d = a * b + b**3
        c = c + c + 1
        c = c + 1 + c + (-a)
        d = d + d * 2 + max(0.0, b + a)
        d = d + 3 * d + max(0.0, b - a)
        e = c - d
        f = e**2
        g = f / 2.0
        g = g + 10.0 / f
        return g

    a = Value(-4.0)
    b = Value(2.0)
    c = a + b
    d = a * b + b**3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).relu()
    d = d + 3 * d + (b - a).relu()
    e = c - d
    f = e**2
    g = f / 2.0
    g = g + 10.0 / f
    g.backward()

    assert math.isclose(g.data, raw(-4.0, 2.0), rel_tol=0, abs_tol=1e-12)
    assert math.isclose(a.grad, finite_difference(raw, [-4.0, 2.0], 0), rel_tol=0, abs_tol=1e-4)
    assert math.isclose(b.grad, finite_difference(raw, [-4.0, 2.0], 1), rel_tol=0, abs_tol=1e-4)


def test_gradients_accumulate_when_value_is_reused():
    a = Value(3.0)
    b = a + a
    b.backward()

    assert b.data == 6.0
    assert a.grad == 2.0


def test_softmax_negative_log_likelihood_gradients():
    logits = [Value(0.0), Value(3.0), Value(-2.0), Value(1.0)]
    counts = [logit.exp() for logit in logits]
    denominator = sum(counts)
    probs = [count / denominator for count in counts]
    loss = -probs[3].log()
    loss.backward()

    expected = [
        0.041772570515350445,
        0.8390245074625319,
        0.005653302662216329,
        -0.8864503806400986,
    ]
    for logit, grad in zip(logits, expected):
        assert math.isclose(logit.grad, grad, rel_tol=0, abs_tol=1e-10)
