import numpy as np
from sklearn.svm import SVC
from scipy.optimize import minimize

class KernelTrainer:
    def __init__(self, quantum_kernel):
        self.qk = quantum_kernel

    def objective(self, theta, X, y):
        K = self.qk.kernel_matrix(X, X, theta)
        clf = SVC(kernel="precomputed")
        clf.fit(K, y)
        return 1 - clf.score(K, y)

    def train(self, X, y, maxiter=60):
        theta0 = np.random.uniform(0, np.pi, self.qk.n)

        result = minimize(
            self.objective,
            theta0,
            args=(X, y),
            method="COBYLA",
            options={"maxiter": maxiter}
        )

        return result.x
