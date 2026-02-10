import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

def load_data(n_samples=120, noise=0.15, test_size=0.3, seed=42):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)

    # Scale features to [0, π] for quantum rotations
    X = np.pi * (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))

    return train_test_split(X, y, test_size=test_size, random_state=seed)
