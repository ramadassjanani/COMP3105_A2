import numpy as np
from scipy.optimize import minimize

# Question 1 (a): Implement minSqHinge
def _sq_hinge_objective_and_gradient(params, X, y, lamb):
    d = X.shape[1]

    # params contains the d feature weights and the intercept.
    w = params[:d]
    w0 = params[d]

    # Linear predictions: z_i = x_i^T w + w0.
    z = X @ w + w0

    # Margins: m ≐ yẑ -> m_i = y_i * z_i
    m = y * z

    # Calculates the squared-hinge loss: (max(0, 1 − m))^2
    hingeLoss = np.maximum(0.0, 1.0 - m)
    hingeLossSqrd = np.sum(hingeLoss ** 2)

    # L2 regularization applies to w, not w0.
    # Regularization -> [(λ/2)*(||w||_2 ^2)] = (λ/2) * (w^T w)
    regularization = 0.5 * lamb * np.dot(w, w)

    # # J(w, w0) = (max(0, 1 − m))^2 + (λ/2) * (w^T w)
    J = hingeLossSqrd + regularization

    # Derivative of squared-hinge loss with respect to z.
    # (max(0, 1 − m))^2 = (max(0, 1 − yẑ))^2
    # dL_i/dz_i = (-2)(y)(max(0, 1 − m_i))
    grad_z = -2.0 * y * hingeLoss

    # Gradients with respect to w.
    # Combines the loss gradient with the regularization gradient.
    # x^T  (-2 * y * max(0, 1 − m_i)) + λw
    grad_w = X.T @ grad_z + lamb * w

    # Gradients with respect to w0.
    # Each z_i contains +w0, so dz_i/dw0 = 1.
    # There is no regularization term for the intercept.
    grad_w0 = np.sum(grad_z)

    # Match the gradient's order to the parameter vector's order.
    gradient = np.concatenate([grad_w, [grad_w0]])

    return J, gradient

# Train a linear classifier using squared-hinge loss and L2 regularization.
def minSqHinge(X, y, lamb):
    X = np.asarray(X, dtype=float)

    # Turns y into a 1D NumPy array of floating-point numbers
    y = np.asarray(y, dtype=float).reshape(-1)
    d = X.shape[1]

    # Start with all feature weights and the intercept equal to zero.
    initial_params = np.zeros(d + 1)

    result = minimize(
        fun=_sq_hinge_objective_and_gradient,
        x0=initial_params,
        args=(X, y, lamb),
        jac=True,
    )

    if not result.success:
        raise RuntimeError(
            f"Squared-hinge optimization failed: {result.message}"
        )

    # Restore the output shapes required by the assignment.
    w = result.x[:d].reshape(d, 1)
    w0 = float(result.x[d])

    return w, w0