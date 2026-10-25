import numpy as np
import pandas as pd
from scipy.optimize import minimize
from cvxopt import matrix, solvers
import pandas as pd
from A2helpers import (
    generateData,
    linearKernel,
    polyKernel,
    gaussKernel,
)

# Question 1: Binary Classification (Primal Form)

# (a): Implement minSqHinge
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

    result = minimize(
        fun=_sq_hinge_objective_and_gradient,
        # Start with all feature weights and the intercept equal to zero.
        x0=np.zeros(d + 1),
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

# (b): Implement minHinge
def minHinge(X, y, lamb, stabilizer=1e-5):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    n, d = X.shape

    # u = [feature weights (w); intercept (w0); n-values of ξi (ξ)].
    # Get's paramaters needed for P matrix
    n_params = d + 1 + n

    # Quadratic term: (1/2) u^T P u = (λ/2) w^T w.
    P = np.zeros((n_params, n_params))
    P[:d, :d] = lamb * np.eye(d)

    # Adds a small value to the diagonal for numerical stability.
    P = P + stabilizer * np.eye(n_params)

    # Linear term: q^T u = ξ_1 + ... + ξ_n.
    q = np.zeros((n_params, 1))
    q[d + 1:, 0] = 1.0

    # Constraint 1: {ξ ⪰ 0_n} -> {-ξ ⪯ 0_n}
    # Thus h1 = 0_n
    G1 = np.hstack([
        np.zeros((n, d)),   # coefficients of w
        np.zeros((n, 1)),   # coefficient of w0
        -np.eye(n),         # coefficients of ξ
    ])
    h1 = np.zeros((n, 1))

    # Note to self: ∆(y)(1_n) = y -> Slide-17
    # Constraint 2: {1_n − ∆(y)(Xw + w0*1n) ⪯ ξ}
    # -> {− ∆(y)(Xw + w0*1_n) - ξ ⪯ -1_n}
    # -> {-∆(y)Xw - ∆(y)(1_n*w0) - ξ}
    # -> {-∆(y)Xw - y*w0 - ξ ⪯ -1_n}
    # Thus G2 = [ −Δ(y)X  -y  -I_n ]
    # Thus h2 = -1_n
    G2 = np.hstack([
        -(y * X),
        -y,
        -np.eye(n),
    ])
    h2 = -np.ones((n, 1))

    # Combine both groups into Gu ⪯ h
    G = np.vstack([G1, G2])
    h = np.vstack([h1, h2])

    # QP solver: cvxopt.solvers.qp(P, q, G, h)
    # NumPy arrays -> CVXOPT matrices
    result = solvers.qp(
        matrix(P),
        matrix(q),
        matrix(G),
        matrix(h),
        options={"show_progress": False},
    )

    if result["status"] != "optimal":
        raise RuntimeError(
            f"Hinge optimization failed: {result['status']}"
        )

    # Converts it to a flat NumPy array:
    # [w_1, ..., w_d, w0, ξ_1, ..., ξ_n]
    u = np.asarray(result["x"]).reshape(-1)

    # Returns the first d-entries - feature weights.
    w = u[:d].reshape(d, 1)
    
    # Returns entry d+1 - the intercept.
    w0 = float(u[d])

    return w, w0

# (c): Implement classify
#Xtest = m x d test matrix
#w = d x 1 vector of weights/params
#w0 = scalar intercept 
#Returns m x 1 prediction vector
def classify(Xtest, w, w0):
    # Linear predictions: z_hat = Xtest w + w0.
    prediction = np.sign((Xtest @ w) + w0)
    
    # Predict +1 for nonnegative values, including exactly zero.
    # Predict -1 for negative values.
    return np.where(prediction == 0, 1, prediction)

# (d): Implement synExperimentsRegularize
def synExperimentsRegularize():
    n_runs = 100
    n_train = 100
    n_test = 1000
    
    lamb_list = [0.001, 0.01, 0.1, 1.]
    gen_model_list = [1, 2, 3]

    # Axes: regularization setting, generative model, run.
    shape = (len(lamb_list), len(gen_model_list), n_runs)
    train_acc_sq_hinge = np.zeros(shape)
    test_acc_sq_hinge = np.zeros(shape)
    train_acc_hinge = np.zeros(shape)
    test_acc_hinge = np.zeros(shape)
    
    # Changed seed to group ##
    np.random.seed(50)

    for r in range(n_runs):
        for i, lamb in enumerate(lamb_list):
            for j, gen_model in enumerate(gen_model_list):
                Xtrain, ytrain = generateData(n=n_train, gen_model=gen_model)
                Xtest, ytest = generateData(n=n_test, gen_model=gen_model)
                
                w, w0 = minSqHinge(Xtrain, ytrain, lamb)

                train_class = classify(Xtrain, w, w0)
                test_class = classify(Xtest, w, w0)

                #Compute Train and Test Accuracy
                train_acc_sq_hinge[i, j, r] = np.mean((train_class == ytrain))
                test_acc_sq_hinge[i, j, r] = np.mean(test_class == ytest)

                w, w0 = minHinge(Xtrain, ytrain, lamb)
                train_class = classify(Xtrain, w, w0)
                test_class = classify(Xtest, w, w0)
                
                #Compute Train and Test Accuracy
                train_acc_hinge[i, j, r] = np.mean((train_class == ytrain))
                test_acc_hinge[i, j, r] = np.mean(test_class == ytest)
    
    # TODO: compute the average accuracies over runs
    # TODO: combine accuracies (sq_hinge and hinge)
    train_acc_all = np.concatenate((train_acc_sq_hinge, train_acc_hinge), axis=1)
    test_acc_all = np.concatenate((test_acc_sq_hinge, test_acc_hinge), axis=1)
    train_acc_all = np.mean(train_acc_all, 2)
    test_acc_all = np.mean(test_acc_all, 2)
    
    # TODO: return 4-by-6 train accuracy and 4-by-6 test accuracy
    return train_acc_all, test_acc_all


# Question 2: Binary Classification (Adjoint Form)
# (a): Implement adjSqHinge
def adjSqHinge(X, y, lamb, kernel_func):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    n = X.shape[0]

    # Joint parameters: [α; α_0].
    u = np.zeros(n + 1)

    # Kernel matrix comparing all training examples.
    K = kernel_func(X, X)
    
    def adjSqHingeObjFunc(params):
        a = params[:n]
        a0 = params[n]

        m_i = y * ((K @ a) + a0)

        # Sum of squared-hinge losses.
        fst = np.sum(np.maximum(0.0, 1.0 - m_i) ** 2)

        # L2 Regularization
        snd = (lamb/2) * a.T @ K @ a

        # objective
        J = fst + snd

        return J

    def adjSqHingeGrad(params):
        a = params[:n]
        a0 = params[n]

        m_i = y * ((K @ a) + a0)

        hingeLoss = np.maximum(0.0, 1.0 - m_i)

        # Loss gradient with respect to α.
        grad_a = -2.0 * ((hingeLoss * y) @ K)
        
        # Adds the derivative of (λ/2) * α^T K α.
        grad_a += (lamb/2) * ((K @ a) + (a.T @ K))
        
        # The intercept has no regularization term.
        grad_a0 = np.sum(-2.0 * hingeLoss * y)
        
        return np.concatenate((grad_a, grad_a0.reshape(-1)), axis=0)

    result = minimize(
        fun= adjSqHingeObjFunc,
        x0 = u,
        # args = (X, y, lamb),
        jac=adjSqHingeGrad,
    )

    if not result.success:
        raise RuntimeError(
            f"Adjoint squared-hinge optimization failed: {result.message}"
        )

    a = result.x[:n].reshape(n, 1)
    a0 = float(result.x[n])

    return a, a0

# (b): Implement adjHinge
def adjHinge(X, y, lamb, kernel_func, stabilizer=1e-5):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    
    n = X.shape[0]

    triangleY = np.diag(y.reshape(-1))

    K = kernel_func(X, X)

    # Quadratic term: (λ/2) * α^T K α.
    P1 = np.concatenate((lamb * K, np.zeros((n, 1 + n))), axis = 1)
    P2 = np.zeros((1 + n, n + 1 + n))
    
    # Construct the quadratic-term matrix.
    P = np.concatenate((P1, P2), axis=0)
    # Add the required diagonal stabilizer once.
    P = P + stabilizer * np.eye(2 * n + 1)

    # Joint parameters: u = [α; α_0; ξ].
    # Linear term: q^T u = sum of ξ_i.
    q = np.concatenate((np.zeros(n + 1), np.ones(n)))
    # print(triangleY.shape, K.shape)
    
    # Constraint 1: {ξ ⪰ 0_n} -> {-ξ <= 0_n}
    G1 = np.concatenate((np.zeros((n,n + 1)), -1 * np.eye(n)), axis = 1)
    
    # Constraint 2:
    # 1n - Δ(y)(Kα + (α_0)(1n))            ⪯ ξ
    # -Δ(y)(Kα + (α_0)(1n)) - ξ            ⪯ -1n
    # (-Δ(y))(K)(α) + (-Δ(y))(1n)(α_0) - ξ ⪯ -1n
    # -Δ(y)K α - y*α_0 - ξ                 ⪯ -1n
    G2 = np.concatenate(
        (
            - 1.0 * triangleY @ K,
            -1.0 * triangleY @ np.ones((n, 1)),
            - 1.0 * np.eye(n)
        ),
        axis = 1
    )
    G = np.concatenate((G1, G2), axis = 0)

    h = np.concatenate((np.zeros(n), -1.0 * np.ones(n)), axis = 0)

    result = solvers.qp(
        matrix(P),
        matrix(q),
        matrix(G),
        matrix(h),
        kktsolver="ldl",
        options={
            "show_progress": False,
            "maxiters": 200,
            "refinement": 2,
        },
    )
    '''
    if result["status"] != "optimal":
        raise RuntimeError(
            "Adjoint hinge optimization failed: "
            f"status={result['status']}, "
            f"iterations={result.get('iterations')}, "
            f"gap={result.get('gap')}"
        )'''

    # Converts it to a flat NumPy array:
    # [α_1, ..., α_n, α_0, ξ_1, ..., ξ_n]
    u = np.asarray(result["x"]).reshape(-1)

    # Returns the first d-entries - feature weights.
    a = u[:n].reshape(n, 1)
    
    # Returns entry d+1 - the intercept.
    a0 = float(u[n])

    return a, a0

# (c): Implement adjClassify
def adjClassify(Xtest, a, a0, X, kernel_func):
    prediction = np.sign((kernel_func(Xtest, X) @ a) + a0)
    
    # Predict +1 when the linear prediction is exactly zero.
    return np.where(prediction == 0, 1, prediction)

# (d): Implement synExperimentsKernel
def synExperimentsKernel():
    n_runs = 10
    n_train = 100
    n_test = 1000
    lamb = 0.001
    
    kernel_list = [
        linearKernel,
        lambda X1, X2: polyKernel(X1, X2, 2),
        lambda X1, X2: polyKernel(X1, X2, 3),
        lambda X1, X2: gaussKernel(X1, X2, 1.0),
        lambda X1, X2: gaussKernel(X1, X2, 0.5),
    ]

    # Used to checks where errors may be found in the try/except
    kernel_names = [
        "Linear",
        "Poly(d=2)",
        "Poly(d=3)",
        "Gauss(sigma=1.0)",
        "Gauss(sigma=0.5)",
    ]
    
    gen_model_list = [1, 2, 3]
    
    # Axes: kernel, generative model, run.
    shape = (len(kernel_list), len(gen_model_list), n_runs)
    train_acc_sq_hinge = np.zeros(shape)
    test_acc_sq_hinge = np.zeros(shape)
    train_acc_hinge = np.zeros(shape)
    test_acc_hinge = np.zeros(shape)
    
    # Changed random seed to 50
    np.random.seed(50)
    
    for r in range(n_runs):
        for i, kernel in enumerate(kernel_list):
            for j, gen_model in enumerate(gen_model_list):
                # Generate separate training and test datasets.
                Xtrain, ytrain = generateData(n=n_train, gen_model=gen_model)
                Xtest, ytest = generateData(n=n_test, gen_model=gen_model)

                # Train models using squared-hinge loss in the adjoint form.
                a, a0 = adjSqHinge(Xtrain, ytrain, lamb, kernel)

                # TODO: compute accuracy on training and test set
                train_acc_sq_hinge[i, j, r] = np.mean(
                    adjClassify(Xtrain, a, a0, Xtrain, kernel) == ytrain
                )
                test_acc_sq_hinge[i, j, r] = np.mean(
                    adjClassify(Xtest, a, a0, Xtrain, kernel) == ytest
                )

                # Train models using hinge loss on the same datasets.
                #a, a0 = adjHinge(Xtrain, ytrain, lamb, kernel)
                try:
                    a, a0 = adjHinge(Xtrain, ytrain, lamb, kernel)
                except RuntimeError as error:
                    raise RuntimeError(
                        "Q2(d) hinge training failed at "
                        f"run={r + 1}/{n_runs}, "
                        f"kernel={kernel_names[i]}, "
                        f"generative model={gen_model}, "
                        f"lambda={lamb}. "
                        f"Details: {error}"
                    ) from error

                # TODO: compute accuracy on training and test set
                train_acc_hinge[i, j, r] = np.mean(
                    adjClassify(Xtrain, a, a0, Xtrain, kernel) == ytrain
                )
                test_acc_hinge[i, j, r] = np.mean(
                    adjClassify(Xtest, a, a0, Xtrain, kernel) == ytest
                )

    # TODO: compute the average accuracies over runs
    # TODO: combine accuracies (sq_hinge and hinge)
    train_acc = np.concatenate((train_acc_sq_hinge, train_acc_hinge), axis=1)
    test_acc = np.concatenate((test_acc_sq_hinge, test_acc_hinge), axis=1)

    # Average across the 10 runs:
    train_acc_avg = np.mean(train_acc, axis=2)
    test_acc_avg = np.mean(test_acc, axis=2)

    # TODO: return 5-by-6 train accuracy and 5-by-6 test accuracy
    return train_acc_avg, test_acc_avg

# Question 3 (5%) Binary Classification (SVM Dual Form)
# (a): Implement dualHinge
def dualHinge(X, y, lamb, kernel_func, stabilizer = 0.00001):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    
    n, d = X.shape

    triangleY = np.diag(y.reshape(-1))

    K = kernel_func(X, X)

    # Joint parameters: u = [α].
    # Linear term: q^T u = -sum(α_i).
    q = -1.0 * np.ones(n)
    # print(triangleY.shape, K.shape)
    
    # Constraint 1: -α <= 0_n
    G1 = -1.0 * np.eye(n)

    # Constraint 2: α <= 1_n
    G2 = np.eye(n)
    
    G = np.concatenate((G1, G2), axis = 0)

    h = np.concatenate((np.zeros(n), np.ones(n)), axis = 0)

    P = (1 / lamb) * (triangleY @ K @ triangleY)
    P += (stabilizer * np.eye(n))

    result = solvers.qp(
        matrix(P),
        matrix(q),
        matrix(G),
        matrix(h),
        A = matrix(y.T),
        b = matrix(np.zeros(1)),
        options={"show_progress": False},
    )
    '''
    if result["status"] != "optimal":
        raise RuntimeError(
            f"Hinge optimization failed: {result['status']}"
        )'''

    # Converts it to a flat NumPy array:
    # [α_1, ..., α_n]
    u = np.asarray(result["x"]).reshape(-1)

    # Returns the first n-entries - feature weights.
    a = u[:n].reshape(n, 1)
    
    # Returns entry d+1 - the intercept.
    i = np.abs(a - 0.5).argmin()

    #print(y[i].shape, X[i].shape, X.shape, triangleY.shape, a.shape)
    b = y[i] - (1/lamb) * (K[i].T @ triangleY @ a)

    #print(y[i], a[i])

    return a, b

# (b): Implement dualClassify
def dualClassify(Xtest, a, b, X, y, lamb, kernel_func):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    a = np.asarray(a, dtype=float).reshape(-1, 1)

    Xtest = np.asarray(Xtest, dtype=float)

    # Was made to reduce line lenth
    # Is just the kernal function
    # Comparisons between test & training examples
    kFunc = kernel_func(Xtest, X)

    # We know that
    # ŷ = sign(ẑ) -> ŷ_test = sign(ẑ)

    # To predict on the whole test dataset:
    # ŷ_test = sign ( (1/λ) * kernel_func(Xtest, X) Δ(y)α* + b* )
    
    # Thus, ẑ = (1/λ) * kernel_func(Xtest, X) Δ(y)α* + b*
    z =  (1.0 / lamb) * (kFunc @ (y * a)) + b

    # Predicts +1 for z >= 0
    # Predicts -1 for x < 0
    yhat = np.where(z >= 0.0, 1, -1)

    return yhat

# (c): cvMnist
def cvMnist(dataset_folder, lamb_list, kernel_list, k=5):
    train_data = pd.read_csv(f"{dataset_folder}/A2train.csv", header=None).to_numpy()
    X = train_data[:, 1:] / 255.
    y = train_data[:, 0][:, None]
    y[y == 4] = -1
    y[y == 9] = 1
    
    cv_acc = np.zeros([k, len(lamb_list), len(kernel_list)])
    
    # Chnaged seed to group ID = 50
    np.random.seed(50)
    
    # TODO: shuffle the indices and divide them using np.array_split
    indices = np.arange(X.shape[0])
    shuffledX = np.random.permutation(np.concatenate((X, y), axis = 1))
    splits = np.array_split(shuffledX, k)
    
    for i, lamb in enumerate(lamb_list):
        for j, kernel_func in enumerate(kernel_list):
            for l in range(k):
                folds = np.array_split(shuffledX, k)

                Xtrain = folds[l][:, :-1]
                ytrain = folds[l][:, -1]

                folds.pop(l)

                valData = np.concatenate(folds)

                Xval = valData[:, :-1]
                yval = valData[:, -1]

                a, b = dualHinge(Xtrain, ytrain, lamb, kernel_func)
                yhat = dualClassify(Xval, a, b, Xtrain, ytrain, lamb, kernel_func)

                cv_acc[l, i, j] = np.mean(yval == yhat)

    # TODO: compute the average accuracies over k folds
    kFoldAcc = np.mean(cv_acc, axis = 0)
    # TODO: identify the best lamb and kernel function
    best = np.argmax(kFoldAcc)
    best_lamb = lamb_list[best // len(lamb_list)]
    best_kernel = kernel_list[best % len(lamb_list)]

    # TODO: return a "len(lamb_list)-by-len(kernel_list)" accuracy variable,
    #       the best lamb and the best kernel
    return kFoldAcc, best_lamb, best_kernel
