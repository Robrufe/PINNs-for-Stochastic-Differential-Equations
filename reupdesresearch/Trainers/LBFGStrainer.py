import tensorflow as tf
import numpy as np
import scipy.optimize as so

import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'

class PINN_LBFGS_Trainer:
    def __init__(self, model, loss_fn):
        self.model = model
        self.loss_fn = loss_fn
        self.iter = 0

    def get_weights(self):
        weights = self.model.trainable_variables
        return tf.concat([tf.reshape(w, [-1]) for w in weights], axis=0)

    def set_weights(self, flat_weights):
        idx = 0
        for var in self.model.trainable_variables:
            shape = var.shape
            size = tf.reduce_prod(shape)
            new_val = tf.reshape(flat_weights[idx: idx + size], shape)
            new_val = tf.cast(new_val, var.dtype)
            var.assign(new_val)
            idx += size

    def loss_and_grad(self, flat_weights):
        self.set_weights(flat_weights)
        with tf.GradientTape() as tape:
            loss = self.loss_fn()
        grads = tape.gradient(loss, self.model.trainable_variables)
        flat_grads = tf.concat([tf.reshape(g, [-1]) for g in grads], axis=0)

        grad_norm = tf.norm(flat_grads).numpy()
        if self.iter % 20 == 0:
            print(f"Step {self.iter}, Loss: {loss.numpy():.6e}, Grad norm: {grad_norm:.6e}")
        self.iter += 1

        if not np.isfinite(loss.numpy()):
            print(f"Warning: Non-finite loss at iter {self.iter}")
        if any([not np.all(np.isfinite(g.numpy())) for g in grads]):
            print(f"Warning: Non-finite gradients at iter {self.iter}")

        return loss.numpy().astype(np.float64), flat_grads.numpy().astype(np.float64)

    def minimize(self):
        init_params = self.get_weights().numpy()
        result = so.minimize(fun=self.loss_and_grad,
                             x0=init_params,
                             jac=True,
                             method='L-BFGS-B',
                             options={'maxiter': 50000,
                                      'maxfun': 50000,
                                      'maxcor': 50,
                                      'maxls': 100,
                                      'ftol': 1e-16})
        self.set_weights(result.x)
        print("L-BFGS finished:", result.message)
        print("Number of iterations:", result.nit)
        print("Number of function evaluations:", result.nfev)
        print("Final loss:", result.fun)
        return result