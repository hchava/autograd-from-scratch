"""No-dependency test runner for environments without pytest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_engine import (
    test_gradients_accumulate_when_value_is_reused,
    test_scalar_expression_matches_finite_difference,
    test_softmax_negative_log_likelihood_gradients,
)
from test_nn import test_mlp_parameter_count, test_tiny_training_step_reduces_loss


def main() -> None:
    tests = [
        test_scalar_expression_matches_finite_difference,
        test_gradients_accumulate_when_value_is_reused,
        test_softmax_negative_log_likelihood_gradients,
        test_mlp_parameter_count,
        test_tiny_training_step_reduces_loss,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print("All tests passed.")


if __name__ == "__main__":
    main()
