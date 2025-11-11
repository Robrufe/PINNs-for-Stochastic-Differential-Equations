import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D #for #D plotting
import tensorflow as tf #for the neural network

if __name__ == "__main__":

    x_min, x_max = -2.0, 2.0
    y_min, y_max = -2.0, 2.0
    grid_size = 200

    x = np.linspace(x_min, x_max, grid_size)
    y = np.linspace(y_min, y_max, grid_size)
    X, Y = np.meshgrid(x, y)

    V = np.load('V.npy')
    U_proj= np.load('U_proj.npy')

    #Neural Network-----------------------------------------------------------------

    m = tf.keras.models.load_model("fkNN.keras")

    x_eval = np.linspace(x_min, x_max, grid_size)
    y_eval = np.linspace(y_min, y_max, grid_size)
    X_eval, Y_eval = np.meshgrid(x_eval, y_eval)

    XY_eval = np.stack([X_eval.ravel(), Y_eval.ravel()], axis=-1)  # shape: (grid_size^2, 2)
    XY_eval_tf = tf.convert_to_tensor(XY_eval, dtype=tf.float32) 
    U_pred = m(XY_eval_tf).numpy().reshape((grid_size, grid_size))

    #plotting ----------------------------------------------------------------------------

    fig = plt.figure(figsize=(18, 5))

    # Monte Carlo
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.plot_surface(X, Y, V.T, cmap='inferno')
    ax1.set_title("Monte Carlo")

    # Linear Projection
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.plot_surface(X, Y, U_proj.T, cmap='plasma')
    ax2.set_title("Linear Projection")

    # Neural Network
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.plot_surface(X_eval, Y_eval, U_pred, cmap='viridis')
    ax3.set_title("Neural Network")

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(V.T, extent=[-2, 2, -2, 2], origin='lower', cmap='inferno')
    plt.colorbar()
    plt.title("Monte Carlo")

    plt.subplot(1, 3, 2)
    plt.imshow(U_proj.T, extent=[-2, 2, -2, 2], origin='lower', cmap='plasma')
    plt.colorbar()
    plt.title("Linear Projection")

    plt.subplot(1, 3, 3)
    plt.imshow(U_pred.T, extent=[-2, 2, -2, 2], origin='lower', cmap='viridis')
    plt.colorbar()
    plt.title("NN Prediction")

    plt.tight_layout()
    plt.show()