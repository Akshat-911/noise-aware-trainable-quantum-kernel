from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import numpy as np

def classical_svm(X_train, X_test, y_train, y_test):
    clf = SVC(kernel="rbf")
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test))

def fixed_quantum_kernel(qk, X_train, X_test, y_train, y_test):
    theta = np.ones(qk.n)

    K_train = qk.kernel_matrix(X_train, X_train, theta)
    K_test = qk.kernel_matrix(X_test, X_train, theta)

    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    return accuracy_score(y_test, clf.predict(K_test))

def trainable_quantum_kernel(qk, theta, X_train, X_test, y_train, y_test):
    K_train = qk.kernel_matrix(X_train, X_train, theta)
    K_test = qk.kernel_matrix(X_test, X_train, theta)

    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    return accuracy_score(y_test, clf.predict(K_test))
