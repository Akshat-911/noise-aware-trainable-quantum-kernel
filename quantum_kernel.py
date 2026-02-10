import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

class TrainableQuantumKernel:
    def __init__(self, n_qubits):
        self.n = n_qubits

    def feature_map(self, x, theta):
        qc = QuantumCircuit(self.n)
        for i in range(self.n):
            qc.ry(x[i], i)
            qc.rz(theta[i], i)
        for i in range(self.n - 1):
            qc.cx(i, i + 1)
        return qc

    def kernel(self, x1, x2, theta):
        qc1 = self.feature_map(x1, theta)
        qc2 = self.feature_map(x2, theta)

        sv1 = Statevector.from_instruction(qc1)
        sv2 = Statevector.from_instruction(qc2)

        return abs(np.vdot(sv1.data, sv2.data)) ** 2

    def kernel_matrix(self, X1, X2, theta):
        K = np.zeros((len(X1), len(X2)))
        for i in range(len(X1)):
            for j in range(len(X2)):
                K[i, j] = self.kernel(X1[i], X2[j], theta)
        return K
