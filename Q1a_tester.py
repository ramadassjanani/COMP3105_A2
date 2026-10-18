import numpy as np
import YourName.A2codes as A2codes


def test_sq_hinge_objective_and_gradient():
    """Check the objective and gradient at zero parameters."""
    print("\n--- Test 1: Zero parameters ---")

    X = np.array([
        [1.0],
        [2.0],
    ])

    # The helper uses one-dimensional labels.
    y = np.array([1.0, -1.0])

    # One feature weight followed by one intercept.
    params = np.array([0.0, 0.0])

    J, gradient = A2codes._sq_hinge_objective_and_gradient(
        params, X, y, lamb=1.0
    )

    print("X:\n", X)
    print("y:", y)
    print("params:", params)
    print("J:", J)
    print("gradient:", gradient)

    # Both margins are zero, so each squared-hinge loss is 1.
    # The regularization term is zero because w = 0.
    np.testing.assert_allclose(J, 2.0)

    # grad_w = 1*(-2) + 2*(2) = 2.
    # grad_w0 = -2 + 2 = 0.
    np.testing.assert_allclose(gradient, [2.0, 0.0])

    print("Test 1 passed.")


def test_nonzero_parameters():
    """Check the loss and regularization gradient with nonzero parameters."""
    print("\n--- Test 2: Nonzero parameters ---")

    X = np.array([
        [1.0],
        [2.0],
    ])
    y = np.array([1.0, -1.0])

    # w = 0.2 and w0 = -0.1.
    params = np.array([0.2, -0.1])
    lamb = 1.0

    J, gradient = A2codes._sq_hinge_objective_and_gradient(
        params, X, y, lamb
    )

    print("params:", params)
    print("J:", J)
    print("gradient:", gradient)

    # z = [0.1, 0.3].
    # m = [0.1, -0.3].
    # Hinge losses = [0.9, 1.3].
    # J = 0.9^2 + 1.3^2 + (1/2)*0.2^2 = 2.52.
    np.testing.assert_allclose(J, 2.52)

    # grad_z = [-1.8, 2.6].
    # grad_w = 1*(-1.8) + 2*(2.6) + 1*0.2 = 3.6.
    # grad_w0 = -1.8 + 2.6 = 0.8.
    np.testing.assert_allclose(gradient, [3.6, 0.8])

    print("Test 2 passed.")


def test_zero_loss_and_margin_boundary():
    """Check margins above 1 and exactly equal to 1."""
    print("\n--- Test 3: Zero loss and margin boundary ---")

    X = np.array([
        [-2.0],
        [-1.0],
        [1.0],
        [2.0],
    ])
    y = np.array([-1.0, -1.0, 1.0, 1.0])

    # w = 1 and w0 = 0 give margins [2, 1, 1, 2].
    params = np.array([1.0, 0.0])
    lamb = 2.0

    J, gradient = A2codes._sq_hinge_objective_and_gradient(
        params, X, y, lamb
    )

    print("J:", J)
    print("gradient:", gradient)

    # All squared-hinge losses and their derivatives are zero.
    # Only regularization remains:
    # J = (2/2)*1^2 = 1.
    # grad_w = lamb*w = 2; grad_w0 = 0.
    np.testing.assert_allclose(J, 1.0)
    np.testing.assert_allclose(gradient, [2.0, 0.0])

    print("Test 3 passed.")


def test_gradient_numerically():
    """Compare the analytical gradient with small parameter changes."""
    print("\n--- Test 4: Numerical gradient comparison ---")

    X = np.array([
        [1.0, 2.0],
        [-1.0, 1.0],
        [2.0, -1.0],
    ])
    y = np.array([1.0, -1.0, 1.0])

    # Two feature weights followed by the intercept.
    params = np.array([0.2, -0.3, 0.1])
    lamb = 0.7
    epsilon = 1e-6

    _, analytical_gradient = (
        A2codes._sq_hinge_objective_and_gradient(
            params, X, y, lamb
        )
    )

    numerical_gradient = np.zeros_like(params)

    # Change one parameter at a time while keeping the others fixed.
    for index in range(params.size):
        params_plus = params.copy()
        params_minus = params.copy()

        params_plus[index] += epsilon
        params_minus[index] -= epsilon

        J_plus, _ = A2codes._sq_hinge_objective_and_gradient(
            params_plus, X, y, lamb
        )
        J_minus, _ = A2codes._sq_hinge_objective_and_gradient(
            params_minus, X, y, lamb
        )

        numerical_gradient[index] = (
            (J_plus - J_minus) / (2.0 * epsilon)
        )

    print("Analytical gradient:", analytical_gradient)
    print("Numerical gradient: ", numerical_gradient)

    np.testing.assert_allclose(
        analytical_gradient,
        numerical_gradient,
        rtol=1e-5,
        atol=1e-6,
    )

    print("Test 4 passed.")


def test_min_sq_hinge():
    """Check training on a simple dataset with a shifted boundary."""
    print("\n--- Test 5: Train using minSqHinge ---")

    X = np.array([
        [0.0],
        [1.0],
        [3.0],
        [4.0],
    ])
    y = np.array([
        [-1.0],
        [-1.0],
        [1.0],
        [1.0],
    ])
    lamb = 0.01

    w, w0 = A2codes.minSqHinge(X, y, lamb)

    print("w:\n", w)
    print("w0:", w0)

    # Check the required output shapes and finite values.
    assert w.shape == (1, 1), (
        f"Expected w shape (1, 1), received {w.shape}"
    )
    assert np.isscalar(w0), "Expected a scalar intercept"
    assert np.all(np.isfinite(w)), "Weights must be finite"
    assert np.isfinite(w0), "Intercept must be finite"

    z = X @ w + w0

    # A zero linear prediction must be assigned class +1.
    predictions = np.where(z >= 0.0, 1, -1)

    print("Linear predictions:\n", z)
    print("Predicted labels:\n", predictions)
    print("Actual labels:\n", y)

    # This simple dataset should be classified correctly.
    np.testing.assert_array_equal(predictions, y)

    # Compare the trained objective with the initial objective.
    initial_params = np.zeros(X.shape[1] + 1)
    trained_params = np.concatenate([w.reshape(-1), [w0]])
    labels = y.reshape(-1)

    initial_J, _ = A2codes._sq_hinge_objective_and_gradient(
        initial_params, X, labels, lamb
    )
    trained_J, _ = A2codes._sq_hinge_objective_and_gradient(
        trained_params, X, labels, lamb
    )

    print("Initial objective:", initial_J)
    print("Trained objective:", trained_J)

    assert trained_J < initial_J, (
        "Training should reduce the objective on this dataset"
    )

    print("Test 5 passed.")


def main():
    test_sq_hinge_objective_and_gradient()
    test_nonzero_parameters()
    test_zero_loss_and_margin_boundary()
    test_gradient_numerically()
    test_min_sq_hinge()

    print("\nAll Q1(a) tests passed.")


if __name__ == "__main__":
    main()