import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 

#neural network only using linear solver, no loss for the Fokker Planck Operator
#change of NN architecture
class fknn2:
    def __init__(self, layers=[128, 128, 128, 128]):
        self.layers = layers
        self.model = self.build_model()

    def build_model(self):
        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(2,)))
        for width in self.layers:
            model.add(tf.keras.layers.Dense(width, activation='tanh',
                                            kernel_initializer='glorot_normal'))
        model.add(tf.keras.layers.Dense(1, ))
        return model
    
    def train(self, xy, v):
        xy = tf.convert_to_tensor(xy, dtype=tf.float32)
        v = tf.convert_to_tensor(v, dtype=tf.float32)
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
        self.model.compile(optimizer=optimizer,
            loss='mse',
            metrics=['mae'])
        self.model.fit(xy, v, epochs=100, batch_size=1024)
        

    def approx(self, xy):
        test_output = self.model.predict(xy)
        print(test_output.min(), test_output.max())
        return self.model.predict(xy)

if __name__ == "__main__":

    x_min, x_max = -2.0, 2.0
    y_min, y_max = -2.0, 2.0
    grid_size = 200

    x = np.linspace(x_min, x_max, grid_size)
    y = np.linspace(y_min, y_max, grid_size)
    X, Y = np.meshgrid(x, y)

    V = np.load('V.npy')
    v_t = V.flatten() #40000
    U_proj = np.load('U_proj.npy')
    print(U_proj.shape) #200, 200

    y_t = np.stack([X.ravel(), Y.ravel()], axis=-1) #40000, 2

    nn = fknn2() #build neural network
    nn.train(y_t, v_t)
    nn.model.save("fknnMCorLS.keras") #save model

    RV = nn.approx(y_t)
    RV = RV.reshape((grid_size, grid_size))

    print("PLOTTING")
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
    ax3.plot_surface(X, Y, RV, cmap='viridis')
    ax3.set_title("Neural Network")

    plt.tight_layout()
    plt.show()