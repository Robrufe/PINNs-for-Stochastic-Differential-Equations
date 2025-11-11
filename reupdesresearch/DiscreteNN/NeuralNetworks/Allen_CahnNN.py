import numpy as np
import tensorflow as tf
from BaseDisNN import BaseDisNN
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))  # adds C/ to sys.path

from Trainers.LBFGStrainer import PINN_LBFGS_Trainer

class AlLen_Cahn_SinNN(BaseDisNN): #discrete time model
    def __init__(self, x0, u0, x1, dt, lb, ub, q, diffcoef, layers):
        super().__init__(x0, u0, x1, dt, lb, ub, q, diffcoef, layers)
    
    def pde(self, u, uxx, ut): #no change in time
        return ut + 5*(u**3 - u) - self.diffcoef*uxx

    def net_U0(self, x_in):  # x_in shape (256, 2)
        N = x_in.shape[0]  #256
        #x and t0
        x = tf.reshape(x_in[:, 0], [-1, 1])
        t0 = tf.reshape(x_in[:, 1], [-1, 1]) #256,1
        #RK stage times
        #print("times:", self.IRK_times.shape) shape: 1,20
        t_rk = t0 + self.IRK_times * self.dt #shape: 256, 20
        # Flatten for model input
        x_rk = tf.repeat(x, self.q, axis=0)
        t_rk_flat = tf.reshape(t_rk, [-1, 1])
        xt_rk = tf.concat([x_rk, t_rk_flat], axis=1)

        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(xt_rk)
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(xt_rk)
                u = self.model(xt_rk)
            u_x = tape1.gradient(u, xt_rk)[:, 0:1]
            u_t = tape1.gradient(u, xt_rk)[:, 1:2]
        u_xx = tape2.gradient(u_x, xt_rk)[:, 0:1]
        F = self.pde(u, u_xx, u_t)
        F = tf.reshape(F, [N, self.q])

        U1 = self.neural_net(x_in)
        U0 = U1 - self.dt * tf.matmul(F, tf.transpose(self.IRK_weights))
        return U0

    def net_U1(self, x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            U1 = self.neural_net(x)
        U1_x = tape.gradient(U1, x)
        return U1, U1_x

    def loss_fn(self): #loss function
        U0_pred = self.net_U0(self.x0) #predicted value of u at first snapshot
        U1_pred, U1_x_pred = self.net_U1(self.x1) #predicted value of u at the bounds

        loss = tf.reduce_mean((self.u0 - U0_pred)**2) #error between observed and approximated
        loss += tf.reduce_mean((U1_pred[0:1] - U1_pred[-1:])**2) #error periodic spatial bounds
        loss += tf.reduce_mean((U1_x_pred[0:1] - U1_x_pred[-1:])**2) #error for periodic derivatives
        return loss

if __name__ == "__main__":
    #train the allen-cahn neural network 
    data = np.load("../data/allen_cahn_diff0_0001.npz")

    x = data["x"]
    t = data["t"]
    u = data["u"]
    q = 20

    #print(x.shape)
    #print(t.shape)
    #print(u.shape)

    idx_t0 = 0 #initial time step
    idx_t1 = 4 #next time step

    x0 = tf.convert_to_tensor(np.stack([x.flatten(), np.full_like(x.flatten(), t[idx_t0])], axis=1), dtype=tf.float32) #array of pairs of x and t
    u0 = tf.convert_to_tensor(u[idx_t0, :], dtype=tf.float32)
    u0 = tf.expand_dims(u0, axis=1)
    x1 = tf.convert_to_tensor(np.stack([x, np.full_like(x, t[idx_t1])], axis=1), dtype=tf.float32) #boundary inputs

    #print(x0.shape) #256,2
    #print("U0 shape:", u0.shape) #256,1
    #print(x1.shape) #256,2

    layers = [100, 100, 100, 100]
    dt = t[idx_t1] - t[idx_t0] #0.1
    lb = tf.constant([x.min(), t.min()], dtype=tf.float32)
    ub = tf.constant([x.max(), t.max()], dtype=tf.float32)
    diffcoef = 0.0001

    allenNN = AlLen_Cahn_SinNN(x0, u0, x1, dt, lb, ub, q, diffcoef, layers)
    model = allenNN.model
    trainer = PINN_LBFGS_Trainer(model=model, loss_fn=allenNN.loss_fn)

    trainer.minimize() #train the model
    model.save("fixedACNN.keras") #save the model, load in other files

    X, T = np.meshgrid(x, t)
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

    U_pred = allenNN.predict1(X_star).numpy()
    U_pred = U_pred.reshape(X.shape)

    error = np.linalg.norm(u - U_pred, 2) / np.linalg.norm(u, 2) 
    print(f"Relative L2 error: {error:.3e}")