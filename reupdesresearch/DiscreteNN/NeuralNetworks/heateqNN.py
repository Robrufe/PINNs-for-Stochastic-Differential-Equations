import tensorflow as tf
import numpy as np 
from BaseDisNN import BaseDisNN

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))  # adds C/ to sys.path

from Trainers.LBFGStrainer import PINN_LBFGS_Trainer
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

class heatNN(BaseDisNN): #neural network for the linear heat equation
    def __init__(self, x0, u0, x1, dt, lb, ub, q, diffcoef, layers):
        super().__init__(x0, u0, x1, dt, lb, ub, q, diffcoef, layers)

    def pde(self, uxx, ut):
        return ut - self.diffcoef*uxx

    def net_U0(self, x_in):
        N = x_in.shape[0]
        x = tf.reshape(x_in[:, 0], [-1, 1])
        t0 = tf.reshape(x_in[:, 1], [-1, 1])
        t_rk = t0 + self.IRK_times * self.dt 
        x_rk = tf.repeat(x, self.q, axis=0)
        t_rk_flat = tf.reshape(t_rk, [-1, 1])
        xt_rk = tf.concat([x_rk, t_rk_flat], axis=1)

        with tf.device("/GPU:0"):
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(xt_rk)
                u = self.model(xt_rk)
            u_t = tape1.gradient(u, xt_rk)[:, 1:2]

        with tf.device("/CPU:0"):
            with tf.GradientTape(persistent=True) as tape2:
                tape2.watch(xt_rk)
                # Must recompute u_x inside CPU scope
                with tf.GradientTape() as tape1_cpu:
                    tape1_cpu.watch(xt_rk)
                    u_cpu = self.model(xt_rk)
                u_x_cpu = tape1_cpu.gradient(u_cpu, xt_rk)[:, 0:1]
            u_xx = tape2.gradient(u_x_cpu, xt_rk)[:, 0:1]

        with tf.device("/GPU:0"):
            F = self.pde(u_xx, u_t)
            F = tf.reshape(F, [N, self.q])

            U1 = self.neural_net(x_in)
            U0 = U1 - self.dt * tf.matmul(F, tf.transpose(self.IRK_weights))

        return U0, F

    def net_U1(self, x): 
        with tf.GradientTape() as tape:
            tape.watch(x)
            U1 = self.neural_net(x)
        U1_x = tape.gradient(U1, x)
        return U1, U1_x

    def loss_fn(self):
        U0_pred, F = self.net_U0(self.x0)   # get PDE residual F here
        U1_pred, U1_x_pred = self.net_U1(self.x1)
    
        loss_pde = tf.reduce_mean(tf.square(F))
        loss_ic = tf.reduce_mean(tf.square(self.u0 - U0_pred))
        loss_bc_u = tf.reduce_mean(tf.square(U1_pred[0:1] - U1_pred[-1:]))
        loss_bc_ux = tf.reduce_mean(tf.square(U1_x_pred[0:1] - U1_x_pred[-1:]))
    
        loss = loss_ic + loss_pde + loss_bc_u + loss_bc_ux
        return loss

if __name__ == "__main__":
    #train the allen-cahn neural network 
    data = np.load("../data/heat_equation_data0_1.npz")

    x = data["x"]
    t = data["t"]
    u = data["u"]
    q = 20

    idx_t0 = 0 #initial time step
    idx_t1 = 8 #next time step

    x0 = tf.convert_to_tensor(np.stack([x.flatten(), np.full_like(x.flatten(), t[idx_t0])], axis=1), dtype=tf.float32) #array of pairs of x and t
    u0 = tf.convert_to_tensor(u[idx_t0, :], dtype=tf.float32)
    u0 = tf.expand_dims(u0, axis=1)
    x1 = tf.convert_to_tensor(np.stack([x, np.full_like(x, t[idx_t1])], axis=1), dtype=tf.float32)

    layers = [200, 200, 200, 200, 200, 200] #deeper but less dense neural network
    dt = t[idx_t1] - t[idx_t0] #0.1
    lb = tf.constant([x.min(), t.min()], dtype=tf.float32)
    ub = tf.constant([x.max(), t.max()], dtype=tf.float32)
    diffcoef = 0.1 #check diffusion term is the same as training data

    heatmodel = heatNN(x0, u0, x1, dt, lb, ub, q, diffcoef, layers)
    model = heatmodel.model

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)

    for k in range(250):
        with tf.GradientTape() as tape:
            loss = heatmodel.loss_fn()
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        if k % 100 == 0:
            print(f"Adam step {k}, loss: {loss.numpy():.6e}")

    trainer = PINN_LBFGS_Trainer(model=model, loss_fn=heatmodel.loss_fn)

    trainer.minimize() #train the model
    model.save("heat_NNnew.h5") #save the model, load in other files

    xtest = np.linspace(-0.996, 0.996, 256)[:, None]
    ttest = np.full_like(xtest, 0.1)  # Must match x1[:, 1]
    xstar = np.hstack([xtest, ttest])

    upred = heatmodel.predict1(xstar)

    error = np.linalg.norm(u[idx_t1] - upred, 2) / np.linalg.norm(u, 2) 
    print(f"Relative L2 error: {error:.3e}")