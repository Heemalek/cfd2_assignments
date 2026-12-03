import numpy as np
import matplotlib.pyplot as plt

from Poisson1D import Mesh1D, PoissonSpectralElement1D

plt.rcParams.update({'font.size': 14})

# Define domain and mesh
x0 = 0.0   # domain start
x1 = 1.0   # domain end
N = 5      # number of elements
p = 1      # discretization order
c = 1.     # convection coefficient
alpha = 1. # diffusion coefficient
element_boundaries = np.linspace(x0,x1,N+1) # position of element boundaries

# Define source term and exact solution
f_func = lambda x: np.zeros_like(x); # f(x)=0
alpha_func = lambda x: alpha * np.ones_like(x); # alpha(x)=alpha

# Define boundary conditions
leftBCtype = 'Dirichlet';
leftBCvalue = 1;
rightBCtype = 'Dirichlet';
rightBCvalue = 2;

# Solve FEM
mesh = Mesh1D(element_boundaries, p);
sem = PoissonSpectralElement1D(mesh, leftBCtype, leftBCvalue, rightBCtype, rightBCvalue);
sem.assemble_elementwise(f_func, alpha_func, c);
u = sem.assemble_global_system_and_solve();

# Evaluate FEM solution
psi, dpsi = mesh.elevated_evaluation();
u_reconstructed = psi @ u;

# plot solution
fig = plt.figure();
ax = fig.add_subplot(111);
# plot each DOF marker with a different colour
ax.plot(mesh.elevated_x.flatten(), u_reconstructed.flatten(), '-', label = 'Numerical Solution');
ax.set_xlabel('x');
ax.set_ylabel('u(x)');
plt.tight_layout();
plt.show();
