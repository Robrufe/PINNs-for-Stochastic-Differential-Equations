from abc import ABC, abstractmethod
import tensorflow as tf
import numpy as np

class BaseDisNN(ABC):
    def __init__(self, x0, u0, x1, dt, lb, ub, q, diffcoef, layers):
        self.x0 = x0
        self.u0 = u0 
        self.x1 = x1
        self.dt = dt
        self.lb = lb
        self.ub = ub
        self.q = q
        self.layers = layers
        self.diffcoef = tf.constant(diffcoef, dtype=tf.float32)
        self.model = self.build_model()

        tmp = np.float32(np.loadtxt(f'../IRKweights/Butcher_IRK{q}.txt', ndmin=2))#irk constants
        self.IRK_weights = tf.constant(tmp[0:(q)**2].reshape((q, q)), dtype=tf.float32)
        self.IRK_times = tf.constant(tmp[q**2 : q**2 + q], dtype=tf.float32)
        self.IRK_times = tf.reshape(self.IRK_times, [1, q])

    def build_model(self):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(2,))) #(x,t) pairs, input layer
        for d in self.layers:
            model.add(tf.keras.layers.Dense(d, activation="gelu", kernel_initializer="glorot_normal", kernel_regularizer=tf.keras.regularizers.l2(1e-6))) #middle layers
        model.add(tf.keras.layers.Dense(1, activation=None)) #last layer
        return model
    
    @abstractmethod
    def pde(self): #base classes must override
        pass
    
    def neural_net(self, x): #normalized x values are passed to the model, it's the forward pass 
        x_norm = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0 
        return self.model(x_norm)

    @abstractmethod
    def net_U0(self):  # x_in shape (256, 2)
        pass

    @abstractmethod
    def net_U1(self):
        pass

    @abstractmethod
    def loss_fn(self): #loss function
        pass

    def predict1(self, x_star): #pass a set of inputs to predicts their outputs
        return self.neural_net(tf.convert_to_tensor(x_star, dtype=tf.float32))