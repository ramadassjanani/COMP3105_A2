"""Run from COMP3105_A2: python Q3_tester.py
Small tests first; then real-data cross-validation. No implementation changes.
Q3(d)'s unseen test dataset cannot be evaluated by this script.
"""
import time
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from YourName import A2codes
from A2helpers import linearKernel, polyKernel, gaussKernel

GROUP_ID = 50
LAMB_LIST = [0.01, 0.1]
KERNEL_NAMES = ["Linear", "Poly(d=2)", "Gauss(sigma=5)"]
KERNEL_LIST = [linearKernel,
               lambda A, B: polyKernel(A, B, 2),
               lambda A, B: gaussKernel(A, B, 5.0)]


def heading(title):
    print("\n" + "=" * 84)
    print(title, flush=True)
    print("=" * 84)


def check_parameters(a, b, n):
    assert isinstance(a, np.ndarray) and a.shape == (n, 1)
    assert np.isscalar(b) and np.isfinite(b)
    assert np.all(np.isfinite(a))


def check_constraints(a, y):
    # QP solutions can differ from exact bounds by small numerical errors.
    assert np.all(a >= -1e-5), "Coefficient below zero"
    assert np.all(a <= 1 + 1e-5), "Coefficient above one"
    residual = float((y.T @ a).item())
    print("Equality residual y.T @ a:", residual)
    assert abs(residual) < 1e-5, "Equality constraint not satisfied"


def test_q3a():
    heading("Q3(a): Dual objective, constraints, coefficients, and intercept")
    X = np.array([[-1.0], [1.0]])
    y = np.array([[-1.0], [1.0]])
    lamb, stabilizer = 0.5, 1e-5
    K = linearKernel(X, X)
    D = np.diag(y.ravel())
    P = D @ K @ D / lamb + stabilizer * np.eye(2)
    print("Step 1: X:\n", X, "\ny:\n", y, "\nK:\n", K)
    print("Step 2: QP reference P:\n", P)
    print("Reference q =", -np.ones(2))
    print("Constraints: 0 <= alpha <= 1; y.T @ alpha = 0.")
    print("Reference matrices are not read from inside dualHinge.")
    a, b = A2codes.dualHinge(X, y, lamb, linearKernel, stabilizer=stabilizer)
    check_parameters(a, b, 2)
    check_constraints(a, y)
    # Equality gives alpha_1=alpha_2=t. Differentiate the stabilized objective.
    expected_t = 1.0 / (2.0 / lamb + stabilizer)
    print("Step 3: Expected coefficients:", expected_t)
    print("Actual coefficients:\n", a, "\nIntercept:", b)
    np.testing.assert_allclose(a, np.full((2, 1), expected_t), atol=2e-3, rtol=0)
    np.testing.assert_allclose(b, 0, atol=2e-3, rtol=0)
    scores = K @ (y * a) / lamb + b
    margins = y * scores
    dual_objective = float(np.sum(a) - 0.5 / lamb * (a.T @ D @ K @ D @ a).item())
    print("Scores:\n", scores, "\nMargins:\n", margins)
    print("Original dual maximization objective:", dual_objective)
    assert dual_objective >= -1e-6
    np.testing.assert_array_equal(np.where(scores >= 0, 1, -1), y)

    print("\nStep 4: Larger stabilizer checks one diagonal addition, not two.")
    stabilizer = 0.2
    a, b = A2codes.dualHinge(X, y, lamb, linearKernel, stabilizer=stabilizer)
    expected_t = 1.0 / (2.0 / lamb + stabilizer)
    np.testing.assert_allclose(a, expected_t * np.ones((2, 1)), atol=1e-3, rtol=0)
    print("PASS: Known dual solution and single stabilizer addition.")


def test_primal_comparison():
    heading("Q3(a-b): Linear-kernel comparison with Q1 and Q2")
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([[-1.0], [-1.0], [1.0], [1.0]])
    Xtest = np.array([[-1.0], [0.5], [2.5], [5.0]])
    lamb = 0.1
    a, b = A2codes.dualHinge(X, y, lamb, linearKernel)
    check_parameters(a, b, len(X))
    check_constraints(a, y)
    w_dual = X.T @ (y * a) / lamb
    scores_dual = Xtest @ w_dual + b
    print("X:\n", X, "\ny:\n", y)
    print("Dual coefficients:\n", a, "\nIntercept:", b)
    print("Reconstructed w = X.T @ (y*a) / lambda:\n", w_dual)
    print("Dual scores on test inputs:\n", scores_dual)
    w, w0 = A2codes.minHinge(X, y, lamb)
    aa, a0 = A2codes.adjHinge(X, y, lamb, linearKernel)
    scores_primal = Xtest @ w + w0
    scores_adjoint = linearKernel(Xtest, X) @ aa + a0
    print("Primal scores:\n", scores_primal)
    print("Adjoint scores:\n", scores_adjoint)
    print("Different stabilized parameterizations need not agree exactly.")
    np.testing.assert_allclose(scores_dual, scores_primal, atol=0.03, rtol=0.01)
    np.testing.assert_allclose(scores_dual, scores_adjoint, atol=0.03, rtol=0.01)
    actual = A2codes.dualClassify(Xtest, a, b, X, y, lamb, linearKernel)
    assert actual.shape == (4, 1)
    np.testing.assert_array_equal(actual, np.where(scores_dual >= 0, 1, -1))
    print("PASS: Approximate primal, adjoint, and dual agreement.")


def test_q3b():
    heading("Q3(b): Prediction calculation independent of training")
    X = np.array([[-1.0], [1.0]])
    y = np.array([[-1.0], [1.0]])
    a = np.array([[0.25], [0.25]])
    Xtest = np.array([[-2.0], [0.0], [3.0]])
    lamb = 0.5
    print("Training X:\n", X, "\ny:\n", y, "\nChosen a:\n", a)
    print("Test X:\n", Xtest, "\nTest-to-training K:\n", linearKernel(Xtest, X))
    print("Expected scores: [-2, 0, 3]; zero must predict +1.")
    actual = A2codes.dualClassify(Xtest, a, 0.0, X, y, lamb, linearKernel)
    print("Actual labels:\n", actual)
    assert actual.shape == (3, 1)
    np.testing.assert_array_equal(actual, [[-1], [1], [1]])
    actual = A2codes.dualClassify(np.array([[0.0]]), a, -0.5, X, y, lamb, linearKernel)
    assert actual.shape == (1, 1)
    np.testing.assert_array_equal(actual, [[-1]])

    print("\nCheck Gaussian prediction using independently calculated distances.")
    X = np.array([[0.0], [2.0], [5.0]])
    y = np.array([[-1.0], [1.0], [-1.0]])
    a = np.array([[0.2], [0.4], [0.2]])
    Xtest = np.array([[0.2], [4.8]])
    distances = (Xtest[:, 0, None] - X[:, 0][None, :]) ** 2
    expected_scores = np.exp(-distances / 2.0) @ (y*a) / 0.5 + 0.1
    kernel = lambda A, B: gaussKernel(A, B, 1.0)
    actual = A2codes.dualClassify(Xtest, a, 0.1, X, y, 0.5, kernel)
    assert actual.shape == (2, 1)
    np.testing.assert_array_equal(actual, np.where(expected_scores >= 0, 1, -1))
    print("PASS: Labels, lambda factor, intercept, zero rule, and nonlinear kernel.")


def test_sizes():
    heading("Q3(a-b): Single-class, different sizes, and nonlinear training")
    cases = [
        (np.array([[2.0, 3.0]]), np.array([[1.0]]), linearKernel),
        (np.zeros((3, 2)), -np.ones((3, 1)), linearKernel),
        (np.eye(4, 6), np.array([[-1.0], [1.0], [-1.0], [1.0]]), linearKernel),
        (np.array([[-2.0], [-1.0], [1.0], [2.0]]),
         np.array([[-1.0], [-1.0], [1.0], [1.0]]),
         lambda A, B: polyKernel(A, B, 2)),
        (np.array([[-2.0], [-1.0], [1.0], [2.0]]),
         np.array([[-1.0], [-1.0], [1.0], [1.0]]),
         lambda A, B: gaussKernel(A, B, 1.0)),
    ]
    for X, y, kernel in cases:
        X_before, y_before = X.copy(), y.copy()
        a, b = A2codes.dualHinge(X, y, 0.2, kernel)
        check_parameters(a, b, len(X))
        check_constraints(a, y)
        actual = A2codes.dualClassify(X, a, b, X, y, 0.2, kernel)
        assert actual.shape == y.shape
        assert np.all(np.isin(actual, [-1, 1]))
        np.testing.assert_array_equal(actual, y)
        np.testing.assert_array_equal(X, X_before)
        np.testing.assert_array_equal(y, y_before)
        print(f"PASS: n={len(X)}, d={X.shape[1]}, a shape={a.shape}")


def test_cv_logic():
    heading("Q3(c): Small controlled check of folds, accuracy, and best selection")
    print("Temporary CSV and temporary stand-in trainers test cvMnist's logic only.")
    print("The real dualHinge and dualClassify are restored automatically afterward.")
    # First pixel uniquely identifies each example after scaling.
    rows = np.zeros((12, 785), dtype=int)
    rows[:, 0] = np.where(np.arange(12) % 2 == 0, 4, 9)
    rows[:, 1] = np.arange(1, 13)
    original_labels = dict(zip(range(1, 13), np.where(rows[:, 0] == 4, -1, 1)))
    kernels = [linearKernel, lambda A, B: polyKernel(A, B, 2)]
    lambs = [0.1, 1.0]
    records = []
    state = {}

    def example_ids(X):
        return tuple(np.rint(X[:, 0] * 255).astype(int))

    def fake_train(X, y, lamb, kernel):
        ids = example_ids(X)
        yy = np.asarray(y).reshape(-1)
        np.testing.assert_array_equal(yy, [original_labels[i] for i in ids])
        assert np.all((X >= 0) & (X <= 1)), "Pixels not scaled to [0,1]"
        state.update(train_ids=ids, train_y=yy.copy(), lamb=lamb, kernel=kernel)
        return np.zeros((len(X), 1)), 0.0

    def fake_predict(Xval, a, b, Xtrain, ytrain, lamb, kernel):
        val_ids = example_ids(Xval)
        assert example_ids(Xtrain) == state['train_ids']
        np.testing.assert_array_equal(np.asarray(ytrain).reshape(-1), state['train_y'])
        assert not set(val_ids) & set(state['train_ids']), "Validation examples used for training"
        assert set(val_ids) | set(state['train_ids']) == set(range(1, 13))
        records.append((lamb, kernel, val_ids))
        labels = np.array([original_labels[i] for i in val_ids])
        # Known best is last row, first column. Other combinations get zero accuracy.
        if not (lamb == lambs[1] and kernel is kernels[0]):
            labels = -labels
        return labels[:, None]

    with tempfile.TemporaryDirectory() as folder:
        pd.DataFrame(rows).to_csv(Path(folder) / 'A2train.csv', header=False, index=False)
        with patch.object(A2codes, 'dualHinge', fake_train), patch.object(A2codes, 'dualClassify', fake_predict):
            table, best_lamb, best_kernel = A2codes.cvMnist(folder, lambs, kernels, k=3)
    print("Expected controlled accuracy matrix: [[0, 0], [1, 0]]")
    print("Actual matrix:\n", table)
    np.testing.assert_allclose(table, [[0, 0], [1, 0]])
    assert best_lamb == lambs[1] and best_kernel is kernels[0]
    assert len(records) == 12, "Expected one fit per fold and candidate"
    np.random.seed(GROUP_ID)
    expected_folds = [tuple((part + 1).tolist()) for part in np.array_split(np.random.permutation(12), 3)]
    for lamb in lambs:
        for kernel in kernels:
            folds = [ids for ll, kk, ids in records if ll == lamb and kk is kernel]
            assert folds == expected_folds, "Check group seed and reuse of the same folds"
            assert sorted(i for fold in folds for i in fold) == list(range(1, 13))
    print("PASS: Label mapping, scaling, held-out folds, shared folds, and best selection.")
    print("This controlled check does not assess classification quality.")


def test_real_cv():
    heading("Q3(c): Real digit data and average validation-accuracy table")
    folder = Path(__file__).resolve().parent
    csv_path = folder / 'A2train.csv'
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    preview = pd.read_csv(csv_path, header=None)
    assert preview.shape[1] == 785, "Expected label plus 784 pixels"
    assert np.all(np.isin(preview.iloc[:, 0].to_numpy(), [4, 9]))
    pixels = preview.iloc[:, 1:].to_numpy()
    assert np.all(np.isfinite(pixels))
    assert np.all((pixels >= 0) & (pixels <= 255))
    print("Dataset shape:", preview.shape)
    del preview, pixels
    print("Candidate lambdas:", LAMB_LIST)
    print("Candidate kernels:", KERNEL_NAMES)
    print("These are starting candidates, not guaranteed optimal choices.")
    print("5 folds x 2 lambdas x 3 kernels = 30 fits; this may take time.", flush=True)
    started = time.perf_counter()
    table, best_lamb, best_kernel = A2codes.cvMnist(str(folder), LAMB_LIST, KERNEL_LIST, k=5)
    print(f"Cross-validation completed in {time.perf_counter() - started:.2f} seconds.")
    assert isinstance(table, np.ndarray) and table.shape == (2, 3)
    assert np.all(np.isfinite(table)) and np.all((table >= 0) & (table <= 1))
    best_kernel_index = next((j for j, kernel in enumerate(KERNEL_LIST) if kernel is best_kernel), None)
    assert best_kernel_index is not None, "Return the selected callable from kernel_list"
    assert best_lamb in LAMB_LIST
    selected = table[LAMB_LIST.index(best_lamb), best_kernel_index]
    assert np.isclose(selected, np.max(table)), "Selected settings do not maximize average accuracy"
    print("\nQ3(c): Average validation accuracy across 5 folds (percentages)")
    print(f"{'lambda':>10}" + ''.join(f"{name:>22}" for name in KERNEL_NAMES))
    print('-' * 76)
    for lamb, row in zip(LAMB_LIST, table):
        print(f"{lamb:10g}" + ''.join(f"{accuracy:22.2%}" for accuracy in row))
    print("Selected lambda:", best_lamb)
    print("Selected kernel:", KERNEL_NAMES[best_kernel_index])
    print(f"Selected average validation accuracy: {selected:.2%}")
    print("Only returned averages are available; individual real-data folds are not exposed.")
    print("Use these actual results and candidate definitions in the PDF.")


def main():
    np.set_printoptions(precision=6, suppress=True)
    failures = []
    tests = (test_q3a, test_primal_comparison, test_q3b, test_sizes, test_cv_logic, test_real_cv)
    for test in tests:
        try:
            test()
        except Exception as error:
            failures.append(test.__name__)
            print(f"\nFAIL: {test.__name__}: {type(error).__name__}: {error}", flush=True)
            print("Continuing with the remaining sections.")
    heading("Q3(d): Unseen test-data evaluation")
    print("The assignment's unseen digit test data are not supplied.")
    print("This script cannot reproduce that evaluation or guarantee its mark.")
    heading("Summary")
    if failures:
        print("Failed sections:", ', '.join(failures))
        print("Fix the failures and rerun before treating printed results as final.")
        raise SystemExit(1)
    print("All implemented Q3 checks passed.")
    print("Passing these examples is not proof of correctness for every possible input.")


if __name__ == '__main__':
    main()
