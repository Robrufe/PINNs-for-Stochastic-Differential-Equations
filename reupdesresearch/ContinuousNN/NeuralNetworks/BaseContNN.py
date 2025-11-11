import tensorflow as tf
import numpy as np
from abc import ABC, abstractmethod

class BaseNN(ABC): 
    def __init__(self, x0, xf, xbr, xbl, u0, lb, ub, diffcoef, layers):
        self.x0 = tf.convert_to_tensor(x0, dtype=tf.float32)
        self.xf = tf.convert_to_tensor(xf, dtype=tf.float32)
        self.xbr = tf.convert_to_tensor(xbr, dtype=tf.float32)
        self.xbl = tf.convert_to_tensor(xbl, dtype=tf.float32)
        self.u0 = tf.convert_to_tensor(u0, dtype=tf.float32)
        self.lb = lb
        self.ub = ub
        self.layers = layers
        self.diffcoef = tf.constant(diffcoef, dtype=tf.float32)
        self.model = self.build_model()

    def build_model(self):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(2,))) #(x,t) pairs, input layer
        for d in self.layers:
            model.add(tf.keras.layers.Dense(d, activation="tanh", kernel_initializer="glorot_normal", kernel_regularizer=tf.keras.regularizers.l2(1e-6))) #middle layers
        model.add(tf.keras.layers.Dense(1, activation=None)) #last layer
        return model
    
    @abstractmethod
    def pde(self): #base classes must override
        pass
    
    @abstractmethod
    def net_U0(self):
        pass

    @abstractmethod
    def net_U(self):
        pass
    
    def neural_net(self, x): #normalized x values are passed to the model, it's the forward pass 
        x_norm = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0 
        return self.model(x_norm)

    @abstractmethod
    def loss_fn(self): #loss function
        pass

    def predict1(self, x_star): #pass a set of inputs to predicts their outputs
        return self.neural_net(tf.convert_to_tensor(x_star, dtype=tf.float32))