#D2. comparison of probability density function of the invariant measure 

#Monte Carlo and Euler-Maruyama vs linear optimizers vs neural network
#2D ring density, stochastic gradient system, two independent brownian motions
#potential: V(x, y) = (x^2 + y^2 -1) 
#sigma = 1

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
import tensorflow as tf
print(tf.config.list_physical_devices())
import gc
#linear solver for min ||u - v||_2 projection and min ||Au||_2^2 + ||u - v||_2^2 optimization

#loss function: 
#2 input, and one output neurons
#sigmoid activation function
#6 hidden layers: 16, 128, 128, 128, 16, 4 (from research paper)
tf.config.run_functions_eagerly(False)
class FKNN:
    def __init__(self, layers=[300, 300, 300, 300], lr=1e-4):
        self.layers = layers
        self.model = self.build_model()
        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        #prevent slowdowns and instability in later epochs
        initial_learning_rate=lr,
        decay_steps=20000,
        decay_rate=0.95
        )
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    def build_model(self):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(2,)))
        for width in self.layers:
            model.add(tf.keras.layers.Dense(width, activation='gelu',
                                            kernel_initializer='glorot_normal', 
                                            kernel_regularizer=tf.keras.regularizers.l2(1e-6)))
        model.add(tf.keras.layers.Dense(1, ))
        return model

    def L_operator(self, x):
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(x)
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(x)
                u = self.model(x)
                x1, x2 = x[:, 0:1], x[:, 1:2] #separate input into two arrays
                r2 = x1**2 + x2**2 #calculate radius
                fx = -4 * x1 * (r2 - 1) + x2 #drift change in x
                fy = -4 * x2 * (r2 - 1) - x1 #drift change in y
                f = tf.concat([fx, fy], axis=1)
                f_times_u = f * u
            du = tape1.gradient(u, x)
            div_f_u = tf.reduce_sum(tape1.gradient(f_times_u, x), axis=1, keepdims=True)
            del tape1
        d2u = tape2.gradient(du, x)
        del tape2
        lap_u = tf.reduce_sum(d2u, axis=1, keepdims=True) #laplacian of u
        Lu = -div_f_u + 0.5 * lap_u #fokker planck eq
        return Lu

    def loss_L1(self, x_batch): #calculate the loss of operator
        Lu = self.L_operator(x_batch) 
        return tf.reduce_mean(tf.square(Lu))

    #when reduce_sum() was used, i noticed the error staying extremely high ~8e2
    #meaning the neural network is unable to learn at several of the reference points
    def loss_L2(self, y_batch, v_batch):
        u_pred = self.model(y_batch)
        return tf.reduce_mean(tf.square(u_pred - v_batch))

    def train_step(self, x_batch, y_batch, v_batch, e, i):
        x_batch = tf.convert_to_tensor(x_batch, dtype=tf.float32)
        y_batch = tf.convert_to_tensor(y_batch, dtype=tf.float32)
        v_batch = tf.convert_to_tensor(v_batch, dtype=tf.float32)

        with tf.GradientTape() as tape:
            loss1 = self.loss_L1(x_batch)
            loss2 = self.loss_L2(y_batch, v_batch)
            loss = loss1 + 10*loss2

        grads = tape.gradient(loss, self.model.trainable_variables)
        clipped_grads1 = [tf.clip_by_norm(g, 5.0) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(clipped_grads1, self.model.trainable_variables))

        if e % 25 == 0 and i % 5 == 0:
            print(f"[Epoch: {e}, Batch {i}] L1: {loss1.numpy():.4e}, L2: {loss2.numpy():.4e}, , Total: {(loss1 + loss2):.4e}")

        del x_batch, y_batch, v_batch, tape
        gc.collect()

        return loss1, loss2

def fokker_planck_residual_tf(U_proj_np, x_min, x_max, y_min, y_max):
    U_proj = tf.convert_to_tensor(U_proj_np, dtype=tf.float32)
    n = tf.shape(U_proj)[0]
    h = (x_max - x_min) / tf.cast(n - 1, tf.float32)

    x = tf.linspace(x_min, x_max, n)
    y = tf.linspace(y_min, y_max, n)
    X, Y = tf.meshgrid(x, y, indexing='ij')

    R2 = X**2 + Y**2
    fx = -4 * X * (R2 - 1) + Y
    fy = -4 * Y * (R2 - 1) - X

    def central_diff(f):
        return (f[2:, 1:-1] - f[:-2, 1:-1]) / (2.0 * h)

    def laplacian(u):
        return (
            (u[2:, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[:-2, 1:-1]) +
            (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2])
        ) / (h**2)
    
    fx_u = fx * U_proj
    fy_u = fy * U_proj

    div_fx_u = central_diff(fx_u)
    div_fy_u = central_diff(tf.transpose(fy_u))[..., tf.newaxis]
    div_fy_u = tf.transpose(tf.squeeze(div_fy_u, axis=-1))

    lap_u = laplacian(U_proj)
    residual = -div_fx_u - div_fy_u + 0.5 * lap_u

    L1_loss = tf.reduce_mean(tf.square(residual))
    return L1_loss.numpy(), residual.numpy()

if __name__ == "__main__":

    x_min, x_max = -2.0, 2.0
    y_min, y_max = -2.0, 2.0
    grid_size = 200

    x = np.linspace(x_min, x_max, grid_size)
    y = np.linspace(y_min, y_max, grid_size)
    X, Y = np.meshgrid(x, y)

    V = np.load('V.npy')
    v = V.flatten()
    U_proj = np.load('U_proj.npy')

    l1, r = fokker_planck_residual_tf(U_proj, x_min, x_max, y_min, y_max)
    print("L1 Loss of Linear Solver:", l1)

    #Neural Network-----------------------------------------------------------------

    Y_ref = np.stack([X.ravel(), Y.ravel()], axis=-1) #40000, 2

    N_X = 10_000  # number of collocation points
    xc = np.random.uniform(x_min, x_max, N_X)
    yc = np.random.uniform(y_min, y_max, N_X)
    X_colloc = np.column_stack((xc, yc)) #100_000, 2
    print(X_colloc.shape)

    fknnI = FKNN()

    num_samples = 1000
    rand_idx = np.random.choice(len(v), size=num_samples, replace=False)

    #1000 total reference points
    v_sub = v[rand_idx]
    xy_sub = Y_ref[rand_idx]

    batch_size_X = 1000
    batch_size_Y = 1000

    n_batches = min(len(X_colloc) // batch_size_X, len(xy_sub) // batch_size_Y)
    print(f"batches: {n_batches}")

    for epoch in range(1001):
        idx_X = np.random.permutation(len(X_colloc))
        idx_Y = np.random.permutation(len(Y_ref))
        for i in range(n_batches): #10 batches
            #x_batch = X_colloc[idx_X[i*batch_size_X:(i+1)*batch_size_X]]
            y_batch = Y_ref[idx_Y[i*batch_size_Y:(i+1)*batch_size_Y]]
            v_batch = v[idx_Y[i*batch_size_Y:(i+1)*batch_size_Y]]
            #y_batch = xy_sub
            #v_batch = v_sub
            fknnI.train_step(y_batch, y_batch, v_batch, epoch, i)

    fknnI.model.save("fkNNfull.keras") #changed name, save other model

    x_eval = np.linspace(x_min, x_max, grid_size)
    y_eval = np.linspace(y_min, y_max, grid_size)
    X_eval, Y_eval = np.meshgrid(x_eval, y_eval)

    XY_eval = np.stack([X_eval.ravel(), Y_eval.ravel()], axis=-1)  # shape: (grid_size^2, 2)
    XY_eval_tf = tf.convert_to_tensor(XY_eval, dtype=tf.float32) 
    U_pred = fknnI.model(XY_eval_tf).numpy().reshape((grid_size, grid_size))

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

    #extra graphs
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

    #get other neural networks working, presentation in beamer, neural networks, wednesday 9:30am