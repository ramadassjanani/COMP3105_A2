"""Run from COMP3105_A2 with: python Q1_tester.py

Imports your implementation without changing it. Q1(d) runs all 100 runs.
Small tests print inputs, parameters, margins, predictions, and checks.
"""

import time
import numpy as np
from YourName import A2codes


def main():
    np.set_printoptions(precision=6, suppress=True)

    print("=" * 78)
    print("Q1(a): Squared-hinge loss and L2 regularization")
    print("=" * 78)
    
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    lamb = 0.01
    print("\nStep 1: Training input X:\n", X)
    print("\nTraining labels y:\n", y)
    print("\nlambda =", lamb)


    print("\n\nStep 2: Call minSqHinge.")
    w, w0 = A2codes.minSqHinge(X, y, lamb)
    print("\nLearned weights w:\n", w)
    print("\nLearned intercept w0:", w0)

    assert isinstance(w, np.ndarray) and w.shape == (1, 1)
    assert np.isscalar(w0) and np.isfinite(w0)
    assert np.all(np.isfinite(w))
    print("\nPASS: Output shapes and finite parameter values.")

    print("\n\nStep 3: Calculate scores, margins, and squared-hinge loss.")
    scores = X @ w + w0
    margins = y * scores
    losses = np.maximum(0.0, 1.0 - margins) ** 2
    objective = np.sum(losses) + 0.5 * lamb * np.sum(w ** 2)
    predictions = np.where(scores >= 0.0, 1, -1)
    print("\nScores:\n", scores)
    print("\nMargins:\n", margins)
    print("\nSquared-hinge losses:\n", losses)
    print("\nPredicted labels:\n", predictions)
    print("\nObjective:", objective)


    np.testing.assert_array_equal(predictions, y)
    assert objective < len(y)
    print("\nPASS: Correct labels and improvement over zero starting parameters.")


    print("\nStep 4: Check a known solution on symmetric examples.")
    X = np.array([[-1.0], [1.0]])
    y = np.array([[-1.0], [1.0]])
    lamb = 2.0
    print("X:\n", X)
    print("y:\n", y)

    # With w0=0 the objective is 2*(1-w)^2 + lamb*w^2/2.
    expected_w = 4.0 / (4.0 + lamb)
    w, w0 = A2codes.minSqHinge(X, y, lamb)
    print("\nExpected w:", expected_w, "; actual w:", w.ravel())
    print("\nExpected w0: 0; actual w0:", w0)

    np.testing.assert_allclose(w, [[expected_w]], atol=2e-3, rtol=0)
    np.testing.assert_allclose(w0, 0.0, atol=2e-3, rtol=0)
    print("\nPASS: Squared-hinge known solution.")

    # =============================================================

    print("\n" + "=" * 78)
    print("Q1(b): Hinge loss and quadratic programming")
    print("=" * 78)

    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    lamb = 0.01
    stabilizer = 1e-5
    print("\nStep 1: X:\n", X)
    print("\ny:\n", y)
    print("\nlambda =", lamb, "; stabilizer =", stabilizer)

    print("\n\nStep 2: Call minHinge.")
    w, w0 = A2codes.minHinge(X, y, lamb, stabilizer=stabilizer)
    print("\nLearned weights w:\n", w)
    print("\nLearned intercept w0:", w0)

    assert isinstance(w, np.ndarray) and w.shape == (1, 1)
    assert np.isscalar(w0) and np.isfinite(w0)
    assert np.all(np.isfinite(w))
    print("\nPASS: Output shapes and finite parameter values.")

    print("\n\nStep 3: Calculate margins and hinge losses.")
    scores = X @ w + w0
    margins = y * scores
    xi = np.maximum(0.0, 1.0 - margins)
    predictions = np.where(scores >= 0.0, 1, -1)
    original_objective = np.sum(xi) + 0.5 * lamb * np.sum(w ** 2)
    stabilized_objective = original_objective + 0.5 * stabilizer * (
        np.sum(w ** 2) + w0 ** 2 + np.sum(xi ** 2)
    )
    print("\nScores:\n", scores)
    print("\nMargins:\n", margins)
    print("\nSmallest permitted xi values / hinge losses:\n", xi)
    print("\nPredicted labels:\n", predictions)
    print("\nOriginal objective:", original_objective)
    print("\nObjective including diagonal stabilizer:", stabilized_objective)

    np.testing.assert_array_equal(predictions, y)
    assert stabilized_objective < len(y) * (1.0 + stabilizer / 2.0)
    print("\nPASS: Correct labels and improvement over w=0, w0=0, xi=1.")
    print("\nNote: xi is reconstructed from margins; internal QP variables are not exposed.")

    print("\n\nStep 4: Check known solutions at two regularization settings.")
    X = np.array([[-1.0], [1.0]])
    y = np.array([[-1.0], [1.0]])
    print("\nX:\n", X)
    print("\ny:\n", y)

    for lamb in (0.1, 4.0):
        # Includes the assignment's stabilizer on w, w0, and xi.
        expected_w = min(1.0, (2.0 + 2.0 * stabilizer) / (lamb + 3.0 * stabilizer))
        w, w0 = A2codes.minHinge(X, y, lamb, stabilizer=stabilizer)
        print(f"lambda={lamb}: expected w={expected_w:.6f}, actual w={w[0, 0]:.6f}, w0={w0:.6f}")
        np.testing.assert_allclose(w, [[expected_w]], atol=2e-3, rtol=0)
        np.testing.assert_allclose(w0, 0.0, atol=2e-3, rtol=0)
    print("PASS: Hinge known solutions.")


    print("\n\nStep 5: Check identical inputs with opposite labels.")
    X = np.zeros((2, 2))
    y = np.array([[-1.0], [1.0]])
    print("\nX:\n", X)
    print("\ny:\n", y)

    for trainer in (A2codes.minSqHinge, A2codes.minHinge):
        w, w0 = trainer(X, y, 0.5)
        print(trainer.__name__, "w =", w.ravel(), "; w0 =", w0)
        np.testing.assert_allclose(w, np.zeros((2, 1)), atol=2e-3, rtol=0)
        np.testing.assert_allclose(w0, 0.0, atol=2e-3, rtol=0)
    print("PASS: Conflicting examples handled without requiring perfect accuracy.")

    # =======================================================

    print("\n" + "=" * 78)
    print("Q1(c): Classification, including exactly zero scores")
    print("=" * 78)

    Xtest = np.array([[-2.0, 0.0], [0.0, 0.0], [3.0, 0.0], [1.0, 2.0]])
    w = np.array([[1.0], [-1.0]])
    w0 = 0.0
    expected = np.array([[-1], [1], [1], [-1]])

    print("\n\nStep 1: Xtest:\n", Xtest)
    print("\nw:\n", w, "\nw0:", w0)

    print("\n\nStep 2: Scores:\n", Xtest @ w + w0)
    actual = A2codes.classify(Xtest, w, w0)

    print("\n\nStep 3: Expected labels:\n", expected)
    print("\nActual labels:\n", actual)

    assert actual.shape == (4, 1)
    np.testing.assert_array_equal(actual, expected)
    print("\nPASS: Negative, positive, and exactly zero scores.")

    print("\n\nStep 4: Check a single example and a nonzero intercept.")
    Xtest = np.array([[2.0, 3.0]])
    w0 = 2.0
    actual = A2codes.classify(Xtest, w, w0)
    print("\nXtest:\n", Xtest, "\nw0:", w0)
    print("\nScore:\n", Xtest @ w + w0, "\nPrediction:\n", actual)

    assert actual.shape == (1, 1)
    np.testing.assert_array_equal(actual, [[1]])
    print("\nPASS: Single-example classification with intercept.")

    # ============================================

    print("\n" + "=" * 78)
    print("Q1(a-c): Additional input sizes")
    print("=" * 78)

    rng = np.random.default_rng(3105)
    for n, d in ((1, 1), (1, 3), (6, 1), (4, 7)):
        X = rng.normal(size=(n, d))
        y = rng.choice([-1.0, 1.0], size=(n, 1))

        print("\n" + "-" * 50)
        print(f"\nn={n}, d={d};\n\nX:\n{X}\n\ny:\n{y}\n\n")

        for trainer in (A2codes.minSqHinge, A2codes.minHinge):
            X_before, y_before = X.copy(), y.copy()
            w, w0 = trainer(X, y, 0.3)
            assert isinstance(w, np.ndarray) and w.shape == (d, 1)
            assert np.isscalar(w0) and np.isfinite(w0)
            assert np.all(np.isfinite(w))
            predictions = A2codes.classify(X, w, w0)
            assert predictions.shape == (n, 1)
            assert np.all(np.isin(predictions, [-1, 1]))
            np.testing.assert_array_equal(X, X_before)
            np.testing.assert_array_equal(y, y_before)
            print(f"PASS: {trainer.__name__}; w={w.ravel()}, w0={w0:.6f}")

    # ============================================

    print("\n" + "=" * 78)
    print("Q1(d): Full regularization experiments")
    print("=" * 78)

    print("\n100 runs; 100 training examples; 1000 test examples per dataset.")
    print("4 lambda values x 3 generative models x 2 losses x 100 runs = 2400 fits.")

    print("\nCalling your function unchanged; using the seed inside A2codes.py.")
    print("Your function does not report individual runs, so this stage may be quiet.")
    print("Small inputs were printed above; the full experiment datasets are local to your function.")

    started = time.perf_counter()
    train_acc, test_acc = A2codes.synExperimentsRegularize()
    elapsed = time.perf_counter() - started
    print(f"\nExperiment completed in {elapsed:.2f} seconds.")

    for name, table in (("Training", train_acc), ("Test", test_acc)):
        assert isinstance(table, np.ndarray), f"{name}: expected a NumPy array"
        assert table.shape == (4, 6), f"{name}: expected (4, 6), got {table.shape}"
        assert np.all(np.isfinite(table)), f"{name}: non-finite accuracy"
        assert np.all((table >= 0.0) & (table <= 1.0)), f"{name}: accuracy outside [0, 1]"
        print(f"PASS: {name} table shape, finite values, and accuracy range.")

    # Print grouped columns in the assignment's order. Values are percentages.
    lamb_labels = ("0.001", "0.01", "0.1", "1.0")
    for title, table in (
        ("Table 1: Training accuracies with different hyper-parameters", train_acc),
        ("Table 2: Test accuracies with different hyper-parameters", test_acc),
    ):
        print("\n" + title)
        print("Accuracy shown as percentages, averaged over 100 runs.")
        print("-" * 78)
        print(f"{'lambda':>8} | {'SqHinge':^30} | {'Hinge':^30}")
        print(f"{'':>8} | {'Model 1':>9} {'Model 2':>9} {'Model 3':>9} | {'Model 1':>9} {'Model 2':>9} {'Model 3':>9}")
        print("-" * 78)
        for label, row in zip(lamb_labels, table):
            print(f"{label:>8} | {row[0]:9.2%} {row[1]:9.2%} {row[2]:9.2%} | {row[3]:9.2%} {row[4]:9.2%} {row[5]:9.2%}")
        print("-" * 78)

    print("\nAll implemented Q1 checks passed.")
    print("Q1(d) checks output structure and ranges, not an independent replay of all runs.")
    print("Use the actual tables for Q1(e); these tests do not establish hidden-test performance.")


if __name__ == "__main__":
    main()
