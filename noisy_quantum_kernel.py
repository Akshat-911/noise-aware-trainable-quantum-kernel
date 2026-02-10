import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

class NoisyQuantumKernel:
    def __init__(self, n_qubits, noise_strength=0.03):
        self.n = n_qubits
        self.simulator = AerSimulator(noise_model=self._noise_model(noise_strength))

    def _noise_model(self, p):
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(
            depolarizing_error(p, 1), ["ry", "rz"]
        )
        noise.add_all_qubit_quantum_error(
            depolarizing_error(2 * p, 2), ["cx"]
        )
        noise.add_all_qubit_readout_error(
            ReadoutError([[1 - p, p], [p, 1 - p]])
        )
        return noise

    def feature_map(self, x, theta):
        qc = QuantumCircuit(self.n)
        for i in range(self.n):
            qc.ry(x[i], i)
            qc.rz(theta[i], i)
        for i in range(self.n - 1):
            qc.cx(i, i + 1)
        return qc

    def kernel(self, x1, x2, theta):
        qc = QuantumCircuit(self.n)
        qc.compose(self.feature_map(x1, theta), inplace=True)
        qc.compose(self.feature_map(x2, theta).inverse(), inplace=True)
        qc.save_statevector()

        result = self.simulator.run(qc).result()
        sv = result.get_statevector()

        return abs(sv[0]) ** 2

    def kernel_matrix(self, X1, X2, theta):
        K = np.zeros((len(X1), len(X2)))
        for i in range(len(X1)):
            for j in range(len(X2)):
                K[i, j] = self.kernel(X1[i], X2[j], theta)
        return K
