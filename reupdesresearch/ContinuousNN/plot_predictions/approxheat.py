import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import matplotlib.animation as animation

def normalize(x):
    lb = np.array([-1.0, 0.0])
    ub = np.array([1.0, 1.0])
    x_norm = 2.0 * (x - lb) / (ub - lb) - 1.0
    return x_norm

if __name__ == "__main__":

    data = np.load("../data/heateq_periodic_data.npz")
    X_f = data["X_f"]
    X_0 = data["X_0"]
    u_0 = data["u_0"]
    X_b_left = data["X_b_left"]
    X_b_right = data["X_b_right"]

    x_0 = X_0[:, 0]
    u_0 = u_0[:, 0]
    
    sorted_indices = np.argsort(x_0)
    x_0_sorted = x_0[sorted_indices]
    u_0_sorted = u_0[sorted_indices]

    trainedm = tf.keras.models.load_model("../NeuralNetworks/heatcollocNN.h5")

    real = np.load("../data/heateq_fipy_periodic0_1.npz")
    ureal = real["u"]
    xreal = real["x"]
    treal = real["t"]

    ts = np.linspace(0, 1, 100)

    fig, ax = plt.subplots(figsize=(8, 4))
    line_pred, = ax.plot([], [], 'r-', label="PINN $\\hat{u}(x, t)$")
    line_true, = ax.plot([], [], 'k--', label="FiPy $u(x, t)$")

    ax.set_xlim(x_0_sorted.min(), x_0_sorted.max())
    ax.set_ylim(-2, 3) 
    ax.set_xlabel('x')
    ax.set_ylabel('u(x, t)')
    ax.set_title('Solution Evolution: $u(x, t)$')
    ax.grid(True)
    ax.legend()

    def update(frame):
        t_val = ts[frame]

        ttest = np.full_like(x_0_sorted, t_val)
        xstar = np.column_stack([x_0_sorted, ttest])
        xstar_norm = normalize(xstar)
        u_pred = trainedm.predict(xstar_norm, verbose=0)

        closest_index = np.argmin(np.abs(treal - t_val))
        u_true = ureal[closest_index]

        line_pred.set_data(x_0_sorted, u_pred)
        line_true.set_data(xreal, u_true)
        ax.set_title(f"Solution Evolution: $u(x, t)$ at t = {t_val:.2f}")
        return line_pred, line_true

    ani = animation.FuncAnimation(fig, update, frames=len(ts), interval=100, blit=True)
    ani.save("solution_comparison.gif", fps=10, dpi=200)
    plt.show()