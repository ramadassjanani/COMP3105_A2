
"""Tests for Q1(b). Keep this file beside A2codes.py and run it directly."""

import numpy as np
from YourName.A2codes import minHinge


def check_outputs(w, w0, d):
    """Check the output shapes and finite parameter values."""
    assert isinstance(w, np.ndarray), "w must be a NumPy array"
    assert w.shape == (d, 1), f"Expected w shape {(d, 1)}, got {w.shape}"
    assert np.isscalar(w0), "w0 must be a scalar"
    assert np.all(np.isfinite(w)), "w contains non-finite values"
    assert np.isfinite(w0), "w0 must be finite"


def objective_from_parameters(X, y, w, w0, lamb, stabilizer):
    """Compute the QP objective using the smallest permitted xi values."""
    margins = y * (X @ w + w0)
    xi = np.maximum(0.0, 1.0 - margins)
    return float(
        np.sum(xi)
        + 0.5 * lamb * np.sum(w ** 2)
        + 0.5 * stabilizer * (np.sum(w ** 2) + w0 ** 2 + np.sum(xi ** 2))
    )


def test_known_solution():
    """A symmetric two-point problem has a known stabilized-QP solution."""
    X = np.array([[-1.0], [1.0]])
    y = np.array([[-1.0], [1.0]])
    stabilizer = 1e-5

    # For these examples, w0 = 0 and both margins equal w.
    # The objective is 2*max(0,1-w) + lamb*w^2/2
    # plus stabilizer*(w^2 + 2*max(0,1-w)^2)/2.
    # Test both zero-loss and positive-loss solutions.
    for lamb in (0.1, 4.0):
        w, w0 = minHinge(X, y, lamb, stabilizer=stabilizer)
        check_outputs(w, w0, d=1)
        expected_w = min(1.0, (2.0 + 2.0 * stabilizer) / (lamb + 3.0 * stabilizer))
        np.testing.assert_allclose(w, [[expected_w]], atol=2e-3, rtol=0)
        np.testing.assert_allclose(w0, 0.0, atol=2e-3, rtol=0)


def test_shifted_boundary():
    """Check a problem where a nonzero intercept is needed."""
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    w, w0 = minHinge(X, y, lamb=0.01)
    check_outputs(w, w0, d=1)
    predictions = np.where(X @ w + w0 >= 0.0, 1, -1)
    np.testing.assert_array_equal(predictions, y)
    assert w0 < 0.0, "This problem requires a negative intercept"


def test_conflicting_labels():
    """Identical inputs with opposite labels cannot both be classified correctly."""
    X = np.zeros((2, 2))
    y = np.array([[-1.0], [1.0]])
    w, w0 = minHinge(X, y, lamb=0.5)
    check_outputs(w, w0, d=2)
    np.testing.assert_allclose(w, np.zeros((2, 1)), atol=2e-3, rtol=0)
    loss = np.sum(np.maximum(0.0, 1.0 - y * (X @ w + w0)))
    np.testing.assert_allclose(loss, 2.0, atol=2e-3, rtol=0)


def test_input_sizes_and_objective():
    """Check n=1, d=1, and several other input sizes without assuming perfect accuracy."""
    rng = np.random.default_rng(3105)
    lamb = 0.3
    stabilizer = 1e-5

    for n, d in ((1, 1), (1, 4), (8, 1), (5, 9), (20, 3)):
        X = rng.normal(size=(n, d))
        y = rng.choice([-1.0, 1.0], size=(n, 1))
        X_before, y_before = X.copy(), y.copy()
        w, w0 = minHinge(X, y, lamb, stabilizer=stabilizer)
        check_outputs(w, w0, d)
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)

        learned = objective_from_parameters(X, y, w, w0, lamb, stabilizer)
        # Feasible starting choice: w=0, w0=0, xi=1 for each example.
        reference = n + 0.5 * stabilizer * n
        assert learned <= reference + 2e-3, (
            f"n={n}, d={d}: objective {learned} exceeds reference {reference}"
        )


def main():
    tests = (
        test_known_solution,
        test_shifted_boundary,
        test_conflicting_labels,
        test_input_sizes_and_objective,
    )
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
    print("All Q1(b) checks passed.")


if __name__ == "__main__":
    main()
