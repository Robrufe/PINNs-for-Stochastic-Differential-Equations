import numpy as np
from tqdm import tqdm
import scipy.sparse as sciosp

def build_fokker_planck_matrix(n=200, x_min=-2, x_max=2, y_min=-2, y_max=2):
    h = (x_max - x_min) / (n - 1)
    N = n * n

    xs = np.linspace(x_min, x_max, n)
    ys = np.linspace(y_min, y_max, n)
    X, Y = np.meshgrid(xs, ys, indexing='ij')

    x_flat = X.flatten()
    y_flat = Y.flatten()

    r2 = x_flat**2 + y_flat**2
    bx_flat = -4 * x_flat * (r2 - 1) + y_flat
    by_flat = -4 * y_flat * (r2 - 1) - x_flat

    A = sciosp.lil_matrix((N, N))

    def idx(i, j):
        return i * n + j

    bx = bx_flat.reshape((n, n))
    by = by_flat.reshape((n, n))

    for i in range(1, n - 1):
        for j in range(1, n - 1):
            k = idx(i, j)

            A[k, idx(i, j)] += -4 / h**2
            A[k, idx(i+1, j)] += 1 / h**2
            A[k, idx(i-1, j)] += 1 / h**2
            A[k, idx(i, j+1)] += 1 / h**2
            A[k, idx(i, j-1)] += 1 / h**2

            A[k, idx(i+1, j)] += -bx[i+1, j] / (2 * h)
            A[k, idx(i-1, j)] +=  bx[i-1, j] / (2 * h)
            A[k, idx(i, j+1)] += -by[i, j+1] / (2 * h)
            A[k, idx(i, j-1)] +=  by[i, j-1] / (2 * h)

    return A.tocsr()

if __name__ == "__main__":

    #Monte Carlo approximation ------------------------------------------------------

    dt = 0.001
    n_steps = 10_000_000
    x_min, x_max = -2.0, 2.0
    y_min, y_max = -2.0, 2.0
    grid_size = 200

    def drift(x, y): #drift, gradient of the potential
        r2 = x**2 + y**2
        dx = -4 * x * (r2 - 1) + y
        dy = -4 * y * (r2 - 1) - x
        return dx, dy

    x = 0.0 #initial single trajectory
    y = 0.0

    hist = np.zeros((grid_size, grid_size), dtype=np.float64) #storage for counts

    for _ in tqdm(range(n_steps), desc="Simulating"): #euler maruyama simulation
        dx, dy = drift(x, y) #drift
        x += dx * dt + np.sqrt(dt) * np.random.randn() 
        y += dy * dt + np.sqrt(dt) * np.random.randn()

        if x_min <= x <= x_max and y_min <= y <= y_max: #check if sde results are inside the domain
            i = int((x - x_min) / (x_max - x_min) * grid_size)
            j = int((y - y_min) / (y_max - y_min) * grid_size)
            hist[i, j] += 1

    hist *= (x_max - x_min)/float(grid_size)*(y_max - y_min)/float(grid_size) #normalize data

    #Linear Projection solver ------------------------------------------------------

    v = hist.flatten() #vector for linear solvers
    A = build_fokker_planck_matrix(n=200) #sparse matrix: Au ~ Lu

    u_proj = v - A.T @ sciosp.linalg.lsqr(A @ A.T, A @ v)[0] #constrained problem

    V = v.reshape((grid_size, grid_size))
    U_proj = u_proj.reshape((grid_size, grid_size))

    np.save('V.npy', V)
    np.save('U_proj.npy', U_proj)