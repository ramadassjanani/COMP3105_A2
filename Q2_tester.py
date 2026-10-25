"""Run from COMP3105_A2 with: python Q2_tester.py

Imports YourName.A2codes without changing it. Small checks display the
calculations; Q2(d) calls the full 10-run experiment and prints Tables 3 and 4.
Failed sections are reported, but remaining sections are still attempted.
"""

import time
import numpy as np
from YourName import A2codes
from A2helpers import linearKernel, polyKernel, gaussKernel


def heading(title):
    print("\n" + "=" * 88)
    print(title, flush=True)
    print("=" * 88)


def check_parameters(a, a0, n):
    assert isinstance(a, np.ndarray), "a must be a NumPy array"
    assert a.shape == (n, 1), f"Expected a shape {(n, 1)}, got {a.shape}"
    assert np.isscalar(a0), "a0 must be a scalar"
    assert np.all(np.isfinite(a)), "a contains non-finite values"
    assert np.isfinite(a0), "a0 must be finite"


def display_calculations(X, y, a, a0, lamb, kernel, squared, stabilizer=0.0):
    K = kernel(X, X)
    scores = K @ a + a0
    margins = y * scores
    xi = np.maximum(0.0, 1.0 - margins)
    losses = xi ** 2 if squared else xi
    regularization = 0.5 * lamb * float((a.T @ K @ a).item())
    objective = float(np.sum(losses) + regularization)
    predictions = np.where(scores >= 0.0, 1, -1)

    print("\nKernel matrix K:\n", K)
    print("\nCoefficients a:\n", a)
    print("Intercept a0:", a0)
    print("\nScores K @ a + a0:\n", scores)
    print("\nMargins y * scores:\n", margins)
    print("\nLosses:\n", losses)
    print("Regularization:", regularization)
    print("Original objective:", objective)
    print("\nPredicted labels:\n", predictions)
    print(f"Training accuracy: {np.mean(predictions == y):.2%}")

    if not squared:
        stabilized = objective + 0.5 * stabilizer * (
            np.sum(a ** 2) + a0 ** 2 + np.sum(xi ** 2)
        )
        print("Objective with ONE required stabilizer addition:", stabilized)
        print("xi is reconstructed as max(0, 1-margin); internal QP xi is not returned.")
    return predictions


def test_q2a_process():
    heading("Q2(a): Squared-hinge loss in the adjoint form")
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    lamb = 0.1
    print("Step 1: Training input X:\n", X)
    print("Training labels y:\n", y)
    print("lambda =", lamb, "; kernel = linear")
    print("\nStep 2: Call adjSqHinge.")
    a, a0 = A2codes.adjSqHinge(X, y, lamb, linearKernel)
    check_parameters(a, a0, len(X))
    print("\nStep 3: Calculate predictions, margins, loss, and regularization.")
    predictions = display_calculations(X, y, a, a0, lamb, linearKernel, True)
    np.testing.assert_array_equal(predictions, y)

    print("\nStep 4: Compare with Q1(a) using the linear kernel.")
    w, w0 = A2codes.minSqHinge(X, y, lamb)
    reconstructed_w = X.T @ a
    Xtest = np.array([[-1.0], [0.5], [2.5], [5.0]])
    primal_scores = Xtest @ w + w0
    adjoint_scores = linearKernel(Xtest, X) @ a + a0
    print("Primal weights:\n", w)
    print("Reconstructed weights X.T @ a:\n", reconstructed_w)
    print("Test inputs:\n", Xtest)
    print("Primal scores:\n", primal_scores)
    print("Adjoint scores:\n", adjoint_scores)
    np.testing.assert_allclose(adjoint_scores, primal_scores, atol=5e-3, rtol=5e-3)
    print("PASS: Predictions, output shapes, and primal/adjoint agreement.")


def test_q2a_known_solution():
    heading("Q2(a): Known solution with K = identity")
    X = np.eye(2)
    y = np.array([[-1.0], [1.0]])
    lamb = 2.0
    # Symmetry gives a = c*y and a0 = 0. Each margin equals c.
    # J(c) = 2*(1-c)^2 + lamb*c^2, so c = 2/(2+lamb).
    expected_a = (2.0 / (2.0 + lamb)) * y
    a, a0 = A2codes.adjSqHinge(X, y, lamb, linearKernel)
    print("X:\n", X, "\ny:\n", y)
    print("Expected a:\n", expected_a, "\nActual a:\n", a)
    print("Expected a0 = 0; actual a0 =", a0)
    check_parameters(a, a0, 2)
    np.testing.assert_allclose(a, expected_a, atol=2e-3, rtol=0)
    np.testing.assert_allclose(a0, 0.0, atol=2e-3, rtol=0)
    print("PASS: Known squared-hinge solution.")


def test_q2b_process():
    heading("Q2(b): Hinge loss and quadratic programming")
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    lamb, stabilizer = 0.1, 1e-5
    n = len(X)
    K = linearKernel(X, X)
    delta_y = np.diag(y.ravel())
    print("Step 1: X:\n", X, "\ny:\n", y)
    print("lambda =", lamb, "; stabilizer =", stabilizer)
    print("\nStep 2: Display the intended QP matrices.")
    print("Joint parameters: u = [alpha; alpha_0; xi].")
    P = np.zeros((2*n + 1, 2*n + 1))
    P[:n, :n] = lamb * K
    P += stabilizer * np.eye(2*n + 1)
    q = np.concatenate((np.zeros(n + 1), np.ones(n)))
    G1 = np.hstack((np.zeros((n, n + 1)), -np.eye(n)))
    G2 = np.hstack((-delta_y @ K, -y, -np.eye(n)))
    G = np.vstack((G1, G2))
    h = np.concatenate((np.zeros(n), -np.ones(n)))
    for name, value in (("P", P), ("q", q), ("G", G), ("h", h)):
        print(f"\n{name}, shape {value.shape}:\n{value}")
    print("These are reference matrices; the tester does not access internal matrices.")

    print("\nStep 3: Call adjHinge.")
    a, a0 = A2codes.adjHinge(X, y, lamb, linearKernel, stabilizer=stabilizer)
    check_parameters(a, a0, n)
    predictions = display_calculations(
        X, y, a, a0, lamb, linearKernel, False, stabilizer
    )
    np.testing.assert_array_equal(predictions, y)

    print("\nStep 4: Compare with Q1(b) using the linear kernel.")
    w, w0 = A2codes.minHinge(X, y, lamb, stabilizer=stabilizer)
    Xtest = np.array([[-1.0], [0.5], [2.5], [5.0]])
    primal_scores = Xtest @ w + w0
    adjoint_scores = linearKernel(Xtest, X) @ a + a0
    print("Primal scores:\n", primal_scores)
    print("Adjoint scores:\n", adjoint_scores)
    print("Stabilizers penalize different parameter vectors; exact equality is not required.")
    np.testing.assert_allclose(adjoint_scores, primal_scores, atol=2e-2, rtol=1e-2)
    print("PASS: Simple predictions and approximate primal/adjoint agreement.")


def test_q2b_stabilizer_once():
    heading("Q2(b): Check that the stabilizer is added ONCE")
    X = np.eye(2)
    y = np.array([[-1.0], [1.0]])
    lamb, stabilizer = 4.0, 0.1
    # K=I, a=c*y, a0=0, xi=(1-c)*1 for this solution.
    # J(c)=2*(1-c)+lamb*c^2+s*(c^2+(1-c)^2).
    # Thus c=(1+s)/(lamb+2*s). A larger s exposes duplicate additions.
    expected_c = (1.0 + stabilizer) / (lamb + 2.0 * stabilizer)
    a, a0 = A2codes.adjHinge(X, y, lamb, linearKernel, stabilizer=stabilizer)
    expected_a = expected_c * y
    print("Use stabilizer=0.1 ONLY for this diagnostic; the default remains 1e-5.")
    print("Expected a for one stabilizer addition:\n", expected_a)
    print("Actual a:\n", a, "\nActual a0:", a0)
    np.testing.assert_allclose(
        a, expected_a, atol=2e-3, rtol=0,
        err_msg="Check whether P receives the stabilizer twice."
    )
    np.testing.assert_allclose(a0, 0.0, atol=2e-3, rtol=0)
    print("PASS: Known hinge solution with one stabilizer addition.")


def test_q2c():
    heading("Q2(c): Classification, including zero and a nonzero intercept")
    X = np.eye(2)
    a = np.array([[1.0], [-1.0]])
    a0 = 0.0
    Xtest = np.array([[-2.0, 0.0], [0.0, 0.0], [3.0, 0.0], [1.0, 2.0]])
    expected = np.array([[-1], [1], [1], [-1]])
    print("Training inputs X:\n", X, "\nChosen coefficients a:\n", a)
    print("Test inputs:\n", Xtest)
    print("Test-to-training kernel matrix:\n", linearKernel(Xtest, X))
    print("Scores:\n", linearKernel(Xtest, X) @ a + a0)
    actual = A2codes.adjClassify(Xtest, a, a0, X, linearKernel)
    print("Expected labels:\n", expected, "\nActual labels:\n", actual)
    assert actual.shape == (4, 1)
    np.testing.assert_array_equal(actual, expected)
    actual = A2codes.adjClassify(np.array([[2.0, 3.0]]), a, 2.0, X, linearKernel)
    assert actual.shape == (1, 1)
    np.testing.assert_array_equal(actual, [[1]])

    print("\nCheck test-to-training matrix orientation with a Gaussian kernel.")
    X = np.array([[0.0], [2.0], [5.0]])
    Xtest = np.array([[0.2], [4.8]])
    a = np.array([[1.0], [-0.5], [-1.0]])
    kernel = lambda A, B: gaussKernel(A, B, 1.0)
    # Independently calculate Gaussian similarities from squared distances.
    distances = (Xtest[:, 0, None] - X[:, 0][None, :]) ** 2
    reference_scores = np.exp(-distances / 2.0) @ a + 0.1
    expected = np.where(reference_scores >= 0.0, 1, -1)
    actual = A2codes.adjClassify(Xtest, a, 0.1, X, kernel)
    assert actual.shape == (2, 1)
    np.testing.assert_array_equal(actual, expected)
    print("PASS: Labels, zero rule, intercept, and m different from n.")


def test_other_sizes_and_kernels():
    heading("Q2(a-c): Additional input sizes and nonlinear kernels")
    rng = np.random.default_rng(3105)
    cases = ((1, 1, linearKernel), (1, 3, linearKernel),
             (4, 7, linearKernel),
             (6, 2, lambda A, B: polyKernel(A, B, 2)),
             (6, 2, lambda A, B: gaussKernel(A, B, 1.0)))
    for n, d, kernel in cases:
        X = rng.normal(scale=0.4, size=(n, d))
        y = rng.choice([-1.0, 1.0], size=(n, 1))
        Xtest = rng.normal(scale=0.4, size=(3, d))
        print(f"\nCase: n={n}, d={d}, kernel matrix shape={kernel(X, X).shape}", flush=True)
        for trainer in (A2codes.adjSqHinge, A2codes.adjHinge):
            X_before, y_before = X.copy(), y.copy()
            a, a0 = trainer(X, y, 0.3, kernel)
            check_parameters(a, a0, n)
            np.testing.assert_array_equal(X, X_before)
            np.testing.assert_array_equal(y, y_before)
            actual = A2codes.adjClassify(Xtest, a, a0, X, kernel)
            assert actual.shape == (3, 1)
            assert np.all(np.isin(actual, [-1, 1]))
            scores = kernel(Xtest, X) @ a + a0
            np.testing.assert_array_equal(actual, np.where(scores >= 0, 1, -1))
            K = kernel(X, X)
            xi = np.maximum(0.0, 1.0 - y * (K @ a + a0))
            squared = trainer is A2codes.adjSqHinge
            loss = np.sum(xi ** 2 if squared else xi)
            objective = float(loss + 0.15 * (a.T @ K @ a).item())
            if not squared:
                objective += 0.5e-5 * (np.sum(a*a) + a0*a0 + np.sum(xi*xi))
            reference = n if squared else n * (1.0 + 0.5e-5)
            assert objective <= reference + 5e-3, "Objective exceeds the zero-parameter reference"
            print(f"PASS: {trainer.__name__}; a shape={a.shape}, objective={objective:.6f}")


def print_table(title, table):
    labels = ("Linear", "Poly(d=2)", "Poly(d=3)", "Gauss(sigma=1)", "Gauss(sigma=0.5)")
    print("\n" + title)
    print("Accuracy shown as percentages, averaged over 10 runs.")
    print("-" * 88)
    print(f"{'Kernel':>18} | {'SqHinge':^32} | {'Hinge':^32}")
    print(f"{'':>18} | {'Model 1':>10} {'Model 2':>10} {'Model 3':>10} | {'Model 1':>10} {'Model 2':>10} {'Model 3':>10}")
    print("-" * 88)
    for label, row in zip(labels, table):
        print(f"{label:>18} | {row[0]:10.2%} {row[1]:10.2%} {row[2]:10.2%} | {row[3]:10.2%} {row[4]:10.2%} {row[5]:10.2%}")
    print("-" * 88)


def test_q2d():
    heading("Q2(d): Full kernel experiments and Tables 3 and 4")
    print("10 runs; 100 training and 1000 test examples; lambda=0.001.")
    print("5 kernels x 3 generative models x 2 losses x 10 runs = 300 fits.")
    print("Calling synExperimentsKernel unchanged; its internal seed is used.")
    print("This stage may take several minutes and may be quiet.", flush=True)
    started = time.perf_counter()
    train_acc, test_acc = A2codes.synExperimentsKernel()
    print(f"Experiment completed in {time.perf_counter() - started:.2f} seconds.")
    for name, table in (("Training", train_acc), ("Test", test_acc)):
        assert isinstance(table, np.ndarray), f"{name}: expected NumPy array"
        assert table.shape == (5, 6), f"{name}: expected (5, 6), got {table.shape}"
        assert np.all(np.isfinite(table)), f"{name}: non-finite accuracy"
        assert np.all((table >= 0) & (table <= 1)), f"{name}: accuracy outside [0, 1]"
    print_table("Table 3: Training accuracies with different kernels", train_acc)
    print_table("Table 4: Test accuracies with different kernels", test_acc)
    print("PASS: Returned table shapes, finite values, and ranges.")
    print("This checks returned tables, not an independent replay of all 300 fits.")


def main():
    np.set_printoptions(precision=6, suppress=True)
    print("Q2 tester: implementation is imported, not modified.")
    print("Each section runs even if an earlier section fails.")
    tests = (test_q2a_process, test_q2a_known_solution, test_q2b_process,
             test_q2b_stabilizer_once, test_q2c, test_other_sizes_and_kernels, test_q2d)
    failures = []
    for test in tests:
        try:
            test()
        except Exception as error:
            failures.append((test.__name__, str(error)))
            print(f"\nFAIL: {test.__name__}: {type(error).__name__}: {error}", flush=True)
            print("Continuing with the remaining sections.")
    heading("Q2 test summary")
    if failures:
        for name, message in failures:
            print(f"FAIL: {name}\n{message}\n")
        print("Some checks failed. Any printed tables use the implementation as supplied.")
        print("Correct the implementation and rerun before using the final tables.")
        raise SystemExit(1)
    print("All implemented Q2 checks passed.")
    print("Use Tables 3 and 4 for Q2(e). The written analysis is not automatically tested.")
    print("These checks do not prove correctness for every input or hidden test.")


if __name__ == "__main__":
    main()
