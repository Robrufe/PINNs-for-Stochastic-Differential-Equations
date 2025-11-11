import numpy as np 
from fipy import CellVariable, PeriodicGrid1D, TransientTerm, DiffusionTerm

#heat equation is the solution to the diffusion pde: u_t = k*u_xx
L = 2  # Length of domain [-1, 1]
nx = 512  # Number of grid points
dx = L / nx  # Grid spacing
Ds = [0.01, 0.1, 1]  # Diffusion coefficients
dt = 0.0005
save_every = 50  # Save every 50 steps

def solve_diffusion_eq(D, steps=2000, dt=0.01, save_every=50):
    mesh = PeriodicGrid1D(nx=nx, dx=dx) #creates a mesh where the ends are connected, to enforce the boundary conditions
    x = mesh.cellCenters[0].value - 1.0  # Rescale from [0, 2] to [-1, 1]

    u = CellVariable(name="u", mesh=mesh, hasOld=True)
    u[:] = x**2 * np.sin(np.pi * x)  #same initial condition as the Allen-Cahn equation

    eq = TransientTerm() == DiffusionTerm(coeff=D) #diffusion pde is linear and 2nd degree
    solution_snapshots = [np.copy(u.value)]
    time_points = [0.0]

    for step in range(1, steps + 1):
        u.updateOld()
        eq.solve(var=u, dt=dt)

        u[:] = np.clip(u.value, -2, 2)

        if step % save_every == 0:
            solution_snapshots.append(np.copy(u.value))
            time_points.append(step * dt)

    Dstr = str(D).replace(".", "_")
    np.savez(f"heat_equation_data{Dstr}.npz", x=x, t=time_points, u=np.array(solution_snapshots))

    print(f'done with file heat_equation_data{Dstr}')

if __name__ == "__main__":
    for D in Ds:
        solve_diffusion_eq(D, dt=dt)