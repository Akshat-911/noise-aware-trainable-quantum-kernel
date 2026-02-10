import matplotlib.pyplot as plt
import numpy as np

def plot_kernel_matrix(K, title):
    plt.imshow(K, cmap="viridis")
    plt.colorbar()
    plt.title(title)
    plt.show()
