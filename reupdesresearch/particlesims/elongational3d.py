import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

epsilon = 0.2
sigma = 1.0
dt = 0.1
steps = 200
L = 5

def surface_z(x, y, t):
    return epsilon * t * (x**2 - y**2)

p1 = np.array([0.0, 0.0])
p2 = np.array([2.0, 1.0])
distances = []

x = np.linspace(0, L, 50)
y = np.linspace(0, L, 50)
X, Y = np.meshgrid(x, y)

fig = plt.figure(figsize=(10, 5))
ax3d = fig.add_subplot(121, projection='3d')
axdist = fig.add_subplot(122)
line_dist, = axdist.plot([], [], 'r-', label='Distance')
axdist.set_xlim(0, steps * dt)
axdist.set_ylim(0, 10)
axdist.set_title("Distance Over Time")
axdist.set_xlabel("Time")
axdist.set_ylabel("Distance")
axdist.legend()

def update(frame):
    global p2
    t = frame * dt

    flow = np.array([epsilon * p2[0], -epsilon * p2[1]])
    noise = sigma * np.random.randn(2) * np.sqrt(dt)
    p2 += flow * dt + noise

    p2 = np.mod(p2, L)

    z1 = surface_z(p1[0], p1[1], t)
    z2 = surface_z(p2[0], p2[1], t)

    dist = np.linalg.norm([p2[0] - p1[0], p2[1] - p1[1], z2 - z1])
    distances.append(dist)

    ax3d.clear()
    Z = surface_z(X, Y, t)
    ax3d.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
    ax3d.scatter(p1[0], p1[1], z1, color='red', s=50, label='Fixed')
    ax3d.scatter(p2[0], p2[1], z2, color='blue', s=50, label='Moving')
    ax3d.set_xlim(0, L)
    ax3d.set_ylim(0, L)

    zmax = np.abs(epsilon * t * L**2)
    ax3d.set_zlim(-zmax, zmax if zmax > 1e-3 else 1)
    ax3d.set_title("Particles on Elongational Flow Surface")
    ax3d.legend()

    times = np.linspace(0, t, len(distances))
    line_dist.set_data(times, distances)
    axdist.set_xlim(0, steps * dt)
    axdist.set_ylim(0, max(5, max(distances) + 1))

ani = FuncAnimation(fig, update, frames=steps, interval=50)
plt.tight_layout()
plt.show()
