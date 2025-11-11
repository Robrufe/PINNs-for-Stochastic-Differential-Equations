import numpy as np
from pyDOE2 import lhs
from fipy import CellVariable, TransientTerm, DiffusionTerm, PeriodicGrid1D, Grid1D

x_min, x_max = -1.0, 1.0
t_min, t_max = 0.0, 1.0

N_f = 25000 #collocation points
N_0 = 500 #initial data
N_b = 500 #boundary data

X_f = lhs(2, N_f) #sampling input points for PINN
X_f[:, 0] = x_min + (x_max - x_min) * X_f[:, 0]
X_f[:, 1] = t_min + (t_max - t_min) * X_f[:, 1]

x0 = np.linspace(x_min, x_max, N_0).reshape(-1, 1)
t0 = np.full_like(x0, t_min)
X_0 = np.hstack([x0, t0])

def exact_u0(x):
    return x**2 * np.sin(np.pi * x) + 0.5*x + 0.5

u_0 = exact_u0(x0)

t_b = np.linspace(t_min, t_max, N_b).reshape(-1, 1)
x_left = np.full_like(t_b, x_min)
x_right = np.full_like(t_b, x_max)

X_b_left = np.hstack([x_left, t_b])
X_b_right = np.hstack([x_right, t_b])
X_b = np.vstack([X_b_left, X_b_right])

np.savez("heateq_periodic_data.npz",
         X_f=X_f,
         X_0=X_0,
         u_0=u_0,
         X_b_left=X_b_left,
         X_b_right=X_b_right) #saved input data

#fipy does calculate the numerical solution across the full domain
diffcoef = 0.05
L = 2.0
nx = 512
dx = L / nx
dt = 0.01
steps = 100

mesh = PeriodicGrid1D(dx=dx, nx=nx)
x = mesh.cellCenters[0].value - 1.0

u0 = x**2 * np.sin(np.pi * x)
u = CellVariable(name="u", mesh=mesh, value=u0)

eq = TransientTerm() == DiffusionTerm(coeff=diffcoef)

u_record = [u.value.copy()]
t_record = [0.0]

for step in range(steps):
    eq.solve(var=u, dt=dt)
    u_record.append(u.value.copy())
    t_record.append((step + 1) * dt)

u_array = np.array(u_record)
x_array = x
t_array = np.array(t_record) 
#saved solution, at 100 snapshots
np.savez(f"heateq_fipy_periodic0_1.npz", x=x_array, t=t_array, u=u_array)