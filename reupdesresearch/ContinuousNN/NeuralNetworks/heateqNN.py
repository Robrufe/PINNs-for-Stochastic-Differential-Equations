import tensorflow as tf
import numpy as np
from BaseContNN import BaseNN

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from Trainers.LBFGStrainer import PINN_LBFGS_Trainer

class heateqNN(BaseNN):
    def __init__(self, x0, xf, xbr, xbl, u0, lb, ub, diffcoef, layers):
        super().__init__(x0, xf, xbr, xbl, u0, lb, ub, diffcoef, layers)
    
    def pde(self, uxx, ut):
        return ut - self.diffcoef*uxx
    
    def net_U0(self, x):
        with tf.GradientTape(persistent=True) as tape1:
            tape1.watch(x)
            with tf.GradientTape(persistent=True) as tape2:
                tape2.watch(x)
                u = self.neural_net(x)
            u_x = tape2.gradient(u, x)[:, 0:1]
            u_t = tape2.gradient(u, x)[:, 1:2]
        u_xx = tape1.gradient(u_x, x)[:, 0:1]

        F = self.pde(u_xx, u_t)
        return u, F
        

    def net_U(self, x): #only use for boundary conditions
        with tf.GradientTape() as tape:
            tape.watch(x)
            U = self.neural_net(x)
        U_x = tape.gradient(U, x)
        return U, U_x

    def loss_fn(self):
        U0_pred, F = self.net_U0(self.x0)   # get PDE residual F here
        U_pred_right, U_x_pred_right = self.net_U(self.xbr)
        U_pred_left, U_x_pred_left = self.net_U(self.xbl)
    
        loss_pde = tf.reduce_mean(tf.square(F)) #pde residual at collocation points
        loss_ic = tf.reduce_mean(tf.square(self.u0 - U0_pred)) #check at initial solution
        loss_bc_u = tf.reduce_mean(tf.square(U_pred_left)) #check boundary conditions
        loss_bc_u += tf.reduce_mean(tf.square(U_pred_right))
        loss_bc_ux = tf.reduce_mean(tf.square(U_x_pred_right - U_x_pred_left))
    
        loss = loss_pde + loss_ic + loss_bc_u + loss_bc_ux
        return loss
    
if __name__ == "__main__":

    data = np.load("../data/heateq_periodic_data.npz")
    X_f = data["X_f"]
    X_0 = data["X_0"]
    u_0 = data["u_0"]
    X_b_left = data["X_b_left"]
    X_b_right = data["X_b_right"]

    lb = tf.constant([-1.0, 0.0], dtype=tf.float32)
    ub = tf.constant([1.0, 1.0], dtype=tf.float32)

    diffcoef = 0.05
    layers = [150, 150, 150, 150, 150]

    heatmodel = heateqNN(X_0, X_f, X_b_right, X_b_left, u_0, lb, ub, diffcoef, layers)
    m = heatmodel.model
    trainer = PINN_LBFGS_Trainer(m, heatmodel.loss_fn)

    trainer.minimize()
    m.save("heatcollocNN.h5")