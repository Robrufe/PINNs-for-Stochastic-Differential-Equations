import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import scipy.io
from tensorflow.keras import layers as kl
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

#model Allen-Cahn with discrete model
#U_t - 0.0001 U_xx + 5u^3 - 5u = 0, x e [-1, 1], t e [0, 1]
#change the coefficient of the diffusion term U_xx (train many models, test accuracy of predictions)

#create a class for the NN (customized)
class AC_NN: 
    def __init__(self, x0, u0, x1, layers, dt, lb, ub, q, diffcoef):
        self.lb = lb
        self.ub = ub #lower and upper bounds on the domain
        self.x0 = tf.convert_to_tensor(x0, dtype=tf.float32) #first snapshot 
        self.x1 = tf.convert_to_tensor(x1, dtype=tf.float32) #final        
        self.u0 = tf.convert_to_tensor(u0, dtype=tf.float32) #solution at first snapshot        
        self.layers = layers #amount of layers [array of neuron counts]
        self.dt = dt #time step
        self.q = max(q,1) #intermediate values 
        self.model = self.build_model(layers) #create the model
        self.diffcoef = tf.constant(diffcoef, dtype=tf.float32)

        tmp = np.float32(np.loadtxt(f'Butcher_IRK{q+1}.txt', ndmin=2))#irk constants
        self.IRK_weights = tf.constant(tmp[0:(q+1)**2].reshape((q+1, q+1)), dtype=tf.float32)
        #self.IRK_times = tf.constant(tmp[(q+1)**2:], dtype=tf.float32)

    def build_model(self, layers):
        model = tf.keras.Sequential() #feed-forward neural network 
        model.add(kl.Input(shape=(1,))) #first layer for the input (num is the badge size) 
        for width in layers[1:-1]:
            model.add(kl.Dense(width, activation='tanh', #dense layer with tanh activation function
                               kernel_initializer='glorot_normal')) #initializes weights from a normal distribution
        model.add(kl.Dense(layers[-1])) #add a last dense layer
        return model #return the model

    def neural_net(self, x): #normalized x values are passed to the model, it's the forward pass 
        x_norm = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0 
        return self.model(x_norm)

    def net_U0(self, x): #second derivative for the first snapshot
        x = tf.convert_to_tensor(x)
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            U = self.neural_net(x)
            U_x = tape.gradient(U, x)
        U_xx = tape.gradient(U_x, x)
        del tape
        F = 5.0 * U - 5.0 * U**3 + self.diffcoef * U_xx
        U0 = U - self.dt * tf.matmul(F, tf.transpose(self.IRK_weights))
        return U0

    def net_U1(self, x): #gradient with respect to x for the second snapshot
        with tf.GradientTape() as tape:
            tape.watch(x)
            U1 = self.neural_net(x)
        U1_x = tape.gradient(U1, x)
        return U1, U1_x

    def loss_fn(self): #loss function
        U0_pred = self.net_U0(self.x0) #predicted value of u, at time t = 0.1
        U1_pred, U1_x_pred = self.net_U1(self.x1) #predicted value of u at the bounds
        #loss = tf.reduce_mean((self.u0 - U0_pred)**2)
        loss = tf.reduce_mean((self.u0 - U0_pred[:, -1:])**2)
        loss += tf.reduce_mean((U1_pred[0,:] - U1_pred[1,:])**2) #loss for periodic boundary conditions
        loss += tf.reduce_mean((U1_x_pred[0,:] - U1_x_pred[1,:])**2)
        return loss

    @tf.function
    def train_step(self, optimizer):
        with tf.GradientTape() as tape:
            loss = self.loss_fn() #get the loss 
        gradients = tape.gradient(loss, self.model.trainable_variables) #trainable_variables are the weights and biases
        optimizer.apply_gradients(zip(gradients, self.model.trainable_variables)) 
        return loss

    def train(self, n_iter): 
        optimizer = tf.keras.optimizers.Adam() #choose Adam optimizer
        for i in range(n_iter): #
            loss = self.train_step(optimizer)
            if i % 2000 == 0:
                print(f"Iter {i}, Loss: {loss.numpy():.3e}") #get the loss every 10 iterations

    def predict(self, x_star): #pass a set of inputs to predicts their outputs
        return self.neural_net(tf.convert_to_tensor(x_star, dtype=tf.float32))

if __name__ == "__main__":

    q = 100
    layers = [200, 200, 200, 200, q+1] #q values for intermediate stages and 1 for the final snapshot (last layer)
    lb = np.array([-1.0])
    ub = np.array([1.0])
    N = 200
    data = scipy.io.loadmat('AC.mat') #initial data 
    t = data['tt'].flatten()[:,None] # T x 1
    x = data['x'].flatten()[:,None] # N x 1
    Exact = np.real(data['uu']).T # T x N
    idx_t0 = 20
    idx_t1 = 40
    dt = t[idx_t1][0] - t[idx_t0][0] #step size 
    
    # Initial data
    noise_u0 = 0.0
    idx_x = np.random.choice(Exact.shape[1], N, replace=False) 
    x0 = x[idx_x,:]
    u0 = Exact[idx_t0:idx_t0+1,idx_x].T
    u0 = u0 + noise_u0*np.std(u0)*np.random.randn(u0.shape[0], u0.shape[1])
      
    # Boundary data
    x1 = np.vstack((lb,ub))
    
    # Test data
    x_star = x

    print(f'dt: {dt}')
    model = AC_NN(x0, u0, x1, layers, dt, lb, ub, q, 0.0001) #0.0001 (try approaching the pde with higher diffusion)
    model.train(5000) #iterations to train
    
    U1_pred = model.predict(x_star)

    error = np.linalg.norm(U1_pred[:,-1] - Exact[idx_t1,:], 2)/np.linalg.norm(Exact[idx_t1,:], 2)
    print('Error: %e' % (error)) #relative L2 error between neural networks predictions and exact solution

    ######################################################################
    ############################# Plotting ###############################
    ######################################################################    

    
    fig = plt.figure(figsize=(8, 9))  # Adjust size as needed
    plt.axis('off')

    # Row 0: Heatmap of u(t,x)
    gs0 = gridspec.GridSpec(1, 1, top=1-0.06, bottom=1-1/2 + 0.1, left=0.15, right=0.85)
    ax0 = plt.subplot(gs0[0])

    h = ax0.imshow(Exact.T, interpolation='nearest', cmap='seismic',
                   extent=[t.min(), t.max(), x_star.min(), x_star.max()],
                   origin='lower', aspect='auto')

    divider = make_axes_locatable(ax0)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(h, cax=cax)

    line = np.linspace(x.min(), x.max(), 2)
    ax0.plot(t[idx_t0]*np.ones(2), line, 'w-', linewidth=1)
    ax0.plot(t[idx_t1]*np.ones(2), line, 'w-', linewidth=1)

    ax0.set_xlabel('$t$')
    ax0.set_ylabel('$x$')
    ax0.set_title('$u(t,x)$', fontsize=10)

    # Row 1: slices at t0 and t1
    gs1 = gridspec.GridSpec(1, 2, top=1-1/2-0.05, bottom=0.15, left=0.15, right=0.85, wspace=0.5)

    # Slice at t0
    ax1 = plt.subplot(gs1[0, 0])
    ax1.plot(x, Exact[idx_t0, :], 'b-', linewidth=2)
    ax1.plot(x0, u0, 'rx', linewidth=2, label='Data')
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('$u(t,x)$')
    ax1.set_title(f'$t = {t[idx_t0][0]:.2f}$', fontsize=10)
    ax1.set_xlim([lb-0.1, ub+0.1])
    ax1.legend(loc='upper center', bbox_to_anchor=(0.8, -0.3), ncol=2, frameon=False)

    # Slice at t1
    ax2 = plt.subplot(gs1[0, 1])
    ax2.plot(x, Exact[idx_t1, :], 'b-', linewidth=2, label='Exact')
    ax2.plot(x_star, U1_pred[:, -1], 'r--', linewidth=2, label='Prediction')
    ax2.set_xlabel('$x$')
    ax2.set_ylabel('$u(t,x)$')
    ax2.set_title(f'$t = {t[idx_t1][0]:.2f}$', fontsize=10)
    ax2.set_xlim([lb-0.1, ub+0.1])
    ax2.legend(loc='upper center', bbox_to_anchor=(0.1, -0.3), ncol=2, frameon=False)

    plt.show()