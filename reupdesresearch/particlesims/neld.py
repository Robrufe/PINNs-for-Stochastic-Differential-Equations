import numpy as np
import matplotlib.pyplot as plt
#1D space 
# Parameters
gamma = 1.0 
sigma = 1.0
dt = 0.01
T = 10.0
steps = 5*int(T / dt)
N = 10000  # number of particles

# Initial conditions
q = np.zeros(N)
p = np.random.randn(N)  # initial momenta (random)

qs = []  # store positions for histogram

# Simulate
for t in range(steps):
    dW = np.sqrt(dt) * np.random.randn(N)
    p += (-q - gamma * p) * dt + sigma * dW
    q += p * dt
    if t % 100 == 0:
        qs.append(q.copy())

# Plot histogram of q at final time
plt.hist(q, bins=100, density=True)
plt.title("Histogram of positions q at final time")
plt.xlabel("q")
plt.ylabel("Density") #particles are closer to 0, very few go past +- 2
plt.grid()
plt.show()

#code smaller examples