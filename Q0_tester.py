from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from A2helpers import (
    gaussKernel,
    generateData,
    linearKernel,
    plotDigit,
    plotPoints,
    polyKernel,
)


def test_data_generators(show_plots=False):
    n_samples = 100
    seed = 0

    for model_id in (1, 2, 3):
        X, y = generateData(
            n=n_samples,
            gen_model=model_id,
            random_seed=seed,
        )

        # Each example has two features and one class label.
        assert X.shape == (n_samples, 2), (
            f"Model {model_id}: unexpected X shape {X.shape}"
        )
        assert y.shape == (n_samples, 1), (
            f"Model {model_id}: unexpected y shape {y.shape}"
        )

        # Check for invalid numeric values and unexpected labels.
        assert np.all(np.isfinite(X)), (
            f"Model {model_id}: X contains NaN or infinity"
        )
        assert np.all(np.isin(y, [-1, 1])), (
            f"Model {model_id}: unexpected labels {np.unique(y)}"
        )

        # Check the known labeling rules for Models 1 and 2.
        if model_id == 1:
            expected_labels = np.sign(X[:, 0] + X[:, 1])
            np.testing.assert_array_equal(
                y.ravel(),
                expected_labels,
            )

        elif model_id == 2:
            squared_radius = X[:, 0] ** 2 + X[:, 1] ** 2
            expected_labels = np.sign(squared_radius - 1.0)
            np.testing.assert_array_equal(
                y.ravel(),
                expected_labels,
            )

        # The same seed should reproduce the same dataset.
        X_repeat, y_repeat = generateData(
            n=n_samples,
            gen_model=model_id,
            random_seed=seed,
        )

        np.testing.assert_array_equal(X, X_repeat)
        np.testing.assert_array_equal(y, y_repeat)

        print(
            f"Model {model_id} passed: "
            f"X={X.shape}, y={y.shape}, labels={np.unique(y)}"
        )

        if show_plots:
            plt.figure()
            plotPoints(X, y)
            plt.title(f"Generated data: Model {model_id}")
            plt.xlabel("Feature 1")
            plt.ylabel("Feature 2")
            plt.legend()
            plt.show()

    print("Data generator checks passed.")


def test_kernels():
    """Compare kernel outputs with small, hand-checkable examples."""
    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    # These points make the dot products easy to check:
    # [a, b] becomes [a, b, a + b].
    B = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    # One output row per point in A; one column per point in B.
    expected_shape = (len(A), len(B))

    expected_linear = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 4.0, 7.0],
    ])

    K_linear = linearKernel(A, B)
    assert K_linear.shape == expected_shape
    np.testing.assert_allclose(
        K_linear,
        expected_linear,
        err_msg="Linear kernel values are incorrect",
    )

    # Degree-2 polynomial kernel: (dot product + 1) squared.
    expected_poly = np.array([
        [4.0, 9.0, 16.0],
        [16.0, 25.0, 64.0],
    ])

    K_poly = polyKernel(A, B, degree=2)
    assert K_poly.shape == expected_shape
    np.testing.assert_allclose(
        K_poly,
        expected_poly,
        err_msg="Polynomial kernel values are incorrect",
    )

    # Squared distances were calculated independently by hand.
    expected_squared_distances = np.array([
        [4.0, 2.0, 1.0],
        [20.0, 18.0, 13.0],
    ])

    # Test two widths, rather than only the special case width=1.
    for width in (1.0, 0.5):
        expected_gauss = np.exp(
            -expected_squared_distances / (2.0 * width ** 2)
        )

        K_gauss = gaussKernel(A, B, width=width)
        assert K_gauss.shape == expected_shape
        np.testing.assert_allclose(
            K_gauss,
            expected_gauss,
            err_msg=f"Gaussian kernel failed for width={width}",
        )

    # Comparing the same points should give a symmetric matrix.
    kernels = (
        linearKernel,
        lambda X1, X2: polyKernel(X1, X2, degree=2),
        lambda X1, X2: gaussKernel(X1, X2, width=1.0),
    )

    for kernel_func in kernels:
        K_self = kernel_func(A, A)
        np.testing.assert_allclose(K_self, K_self.T)

    # Gaussian similarity is 1 when a point is compared with itself.
    K_gauss_self = gaussKernel(A, A, width=1.0)
    np.testing.assert_allclose(
        np.diag(K_gauss_self),
        np.ones(len(A)),
    )

    print("Kernel checks passed.")


def test_squared_hinge():
    """Check losses for wrong, borderline, and comfortable predictions."""
    margins = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])

    # A margin of at least 1 has no shortfall and therefore no loss.
    shortfalls = np.maximum(0.0, 1.0 - margins)
    losses = shortfalls ** 2

    expected_losses = np.array([4.0, 1.0, 0.25, 0.0, 0.0])

    np.testing.assert_allclose(
        losses,
        expected_losses,
        err_msg="Squared-hinge losses are incorrect",
    )

    print("\nSquared-hinge examples:")
    for margin, loss in zip(margins, losses):
        print(f"  Margin = {margin:4.1f}, loss = {loss:.2f}")

    print("Squared-hinge checks passed.")


def preview_digit(csv_path):
    """Check and display one CSV example, not the entire dataset."""
    # Column 0 is the digit label; the remaining columns are pixels.
    row = pd.read_csv(
        csv_path,
        header=None,
        nrows=1,
    ).to_numpy()[0]

    # Validate the original label before converting it for display.
    label = row[0]
    pixels = row[1:]

    assert label in (4, 9), f"Unexpected digit label: {label}"
    assert pixels.shape == (784,), (
        f"Expected 784 pixels, got {pixels.size}"
    )
    assert np.all(np.isfinite(pixels)), (
        "Pixel values contain NaN or infinity"
    )
    assert np.all((pixels >= 0) & (pixels <= 255)), (
        "Pixel values must be between 0 and 255"
    )

    print(f"\nDigit label: {int(label)}")
    print(f"Number of pixels: {pixels.size}")
    print("Digit preview checks passed.")

    # plotDigit reshapes the 784 pixels into a 28-by-28 image.
    plotDigit(pixels)


def main():
    test_data_generators(show_plots=True)
    test_kernels()
    test_squared_hinge()

    # This assumes the CSV is in the same folder as this Python script.
    csv_path = Path(__file__).resolve().parent / "A2train.csv"
    preview_digit(csv_path)

    print("\nAll Q0 checks completed.")


if __name__ == "__main__":
    main()