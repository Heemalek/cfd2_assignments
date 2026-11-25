import numpy as np
import matplotlib.pyplot as plt

from Poisson1D import Mesh1D, PoissonSpectralElement1D

# Define domain and mesh
x0 = 0.0  # domain start
x1 = 1.0  # domain end
N = 10    # number of elements
p = 1     # discretization order
element_boundaries = np.linspace(x0,x1,N+1) # position of element boundaries

# Define source term and exact solution
f_func = lambda x: 4*np.pi**2 * np.sin(2*np.pi * x);
u_exact = lambda x: np.sin(2*np.pi * x);
dudx_exact = lambda x: 2*np.pi * np.cos(2*np.pi * x);

# Define boundary conditions
leftBCtype = 'Dirichlet';
leftBCvalue = u_exact(x0);
rightBCtype = 'Dirichlet';
rightBCvalue = u_exact(x1);

# Solve FEM
mesh = Mesh1D(element_boundaries, p);
sem = PoissonSpectralElement1D(mesh, leftBCtype, leftBCvalue, rightBCtype, rightBCvalue);
sem.assemble_elementwise(f_func);

# Compute norms
L2_norm = sem.computeL2norm(u_exact);
H10_norm = sem.computeH10norm(dudx_exact);

L2_norm_expected = 0.01088845665094672
H10_norm_expected = 0.8138904821494978
print("Expected L2 norm: ", L2_norm_expected);
print("Computed L2 norm: ", L2_norm);
print("Expected H10 norm: ", H10_norm_expected);
print("Computed H10 norm: ", H10_norm);

assert np.isclose(L2_norm, L2_norm_expected, atol=1e-10), "L2 norm does not match expected value"
assert np.isclose(H10_norm, H10_norm_expected, atol=1e-10), "H10 norm does not match expected value"



