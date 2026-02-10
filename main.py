from data import load_data
from quantum_kernel import TrainableQuantumKernel
from noisy_quantum_kernel import NoisyQuantumKernel
from kernel_training import KernelTrainer
from experiments import (
    classical_svm,
    fixed_quantum_kernel,
    trainable_quantum_kernel
)

def main():
    X_train, X_test, y_train, y_test = load_data()

    # Noiseless
    qk = TrainableQuantumKernel(n_qubits=2)
    trainer = KernelTrainer(qk)
    theta_opt = trainer.train(X_train, y_train)

    # Noisy
    qk_noisy = NoisyQuantumKernel(n_qubits=2)

    print("\n=== RESULTS ===")
    print("Classical SVM:",
          classical_svm(X_train, X_test, y_train, y_test))
    print("Fixed Quantum Kernel:",
          fixed_quantum_kernel(qk, X_train, X_test, y_train, y_test))
    print("Trainable Quantum Kernel:",
          trainable_quantum_kernel(qk, theta_opt, X_train, X_test, y_train, y_test))
    # Subsample for noisy evaluation (performance)
    X_train_small = X_train[:20]
    y_train_small = y_train[:20]
    X_test_small = X_test[:20]
    y_test_small = y_test[:20]

    print("Noisy Trainable Quantum Kernel:",
        trainable_quantum_kernel(
            qk_noisy,
            theta_opt,
            X_train_small,
            X_test_small,
            y_train_small,
            y_test_small
        ))


if __name__ == "__main__":
    main()
