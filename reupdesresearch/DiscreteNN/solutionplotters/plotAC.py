import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
import tensorflow as tf

# Load data
data = np.load("../data/allen_cahn_diff0_0001.npz")
x = data["x"]
t = data["t"]
u = data["u"]

X, T = np.meshgrid(x, t)
X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))

model = tf.keras.models.load_model("../NeuralNetworks/fixedACNN.keras")

U_pred = model(tf.convert_to_tensor(X_star, dtype=tf.float32)).numpy()
U_pred = U_pred.reshape(X.shape)

idx_t0 = 0
idx_t1 = 4

x_star = x
U1_pred = U_pred[idx_t1, :]

lb, ub = -1, 1

fig = plt.figure(figsize=(8, 9))
plt.axis('off')

gs0 = gridspec.GridSpec(1, 1, top=1-0.06, bottom=1-1/2 + 0.1, left=0.15, right=0.85)
ax0 = plt.subplot(gs0[0])

h = ax0.imshow(U_pred.T, interpolation='nearest', cmap='seismic',
               extent=[t.min(), t.max(), x.min(), x.max()],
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

gs1 = gridspec.GridSpec(1, 2, top=1-1/2-0.05, bottom=0.15, left=0.15, right=0.85, wspace=0.5)

ax1 = plt.subplot(gs1[0, 0])
ax1.plot(x, u[idx_t0, :], 'b-', linewidth=2)
ax1.plot(x, u[idx_t0, :], 'rx', linewidth=2, label='Data')
ax1.set_xlabel('$x$')
ax1.set_ylabel('$u(t,x)$')
ax1.set_title(f'$t = {t[idx_t0]:.2f}$', fontsize=10)
ax1.set_xlim([lb-0.1, ub+0.1])
ax1.legend(loc='upper center', bbox_to_anchor=(0.8, -0.3), ncol=2, frameon=False)

ax2 = plt.subplot(gs1[0, 1])
ax2.plot(x, u[idx_t1, :], 'b-', linewidth=2, label='Exact')
ax2.plot(x_star, U1_pred, 'r--', linewidth=2, label='Prediction')
ax2.set_xlabel('$x$')
ax2.set_ylabel('$u(t,x)$')
ax2.set_title(f'$t = {t[idx_t1]:.2f}$', fontsize=10)
ax2.set_xlim([lb-0.1, ub+0.1])
ax2.legend(loc='upper center', bbox_to_anchor=(0.1, -0.3), ncol=2, frameon=False)

plt.show()