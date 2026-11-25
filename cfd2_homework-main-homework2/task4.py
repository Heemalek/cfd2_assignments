import numpy as np
import matplotlib.pyplot as plt

from Poisson1D import Mesh1D, PoissonSpectralElement1D

# Define domain and mesh
x0 = 0.0  # domain start
x1 = 1.0  # domain end
# Hint: use for loops to loop over the various N and p values


N = np.array([4, 8, 16, 32, 64, 128])    # number of elements
P = np.array([1, 2, 3, 4])     # discretization order

L2_data_set = []
H10_data_set = []

for n in N:

    L2_results_per_N = []
    H10_results_per_N = []

    for p in P:
        element_boundaries = np.linspace(x0,x1,n+1) # position of element boundaries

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

        print("L2 norm for polynomial degree ", p, "and number of elements ", n, ": ", L2_norm);
        print("H10 norm for polynomial degree ", p, "and number of elements ", n, ": ", H10_norm);

        L2_results_per_N.append(L2_norm)
        H10_results_per_N.append(H10_norm)

    L2_data_set.append(L2_results_per_N)
    H10_data_set.append(H10_results_per_N)

# rows = N values, columns = p values
L2_data_set = np.array(L2_data_set)
H10_data_set = np.array(H10_data_set)


# convergence rates
L2_convergence_rates = []
H10_convergence_rates = []

for p in range(len(P)): #finding the slope of each line, just dL2/dN. Added a - to have a positive.
    L2_rate = -np.log(L2_data_set[0, p] / L2_data_set[-1, p]) / np.log(N[0] / N[-1])
    L2_convergence_rates.append(L2_rate)

    H10_rate = -np.log(H10_data_set[0, p] / H10_data_set[-1, p]) / np.log(N[0] / N[-1])
    H10_convergence_rates.append(H10_rate)



#plotting stuff
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for p in range(len(P)):
    ax[0].loglog(N, L2_data_set[:, p], label=f'p={P[p]}, conv. rate={L2_convergence_rates[p]:.3f}')
    ax[1].loglog(N, H10_data_set[:, p], label=f'p={P[p]}, conv. rate={H10_convergence_rates[p]:.3f}')

ax[0].set_xlabel('Elements (N)')
ax[0].set_ylabel('L2 Norm')
ax[0].set_title('Convergence of L2 Norm')
ax[0].legend(loc = "lower left")

ax[1].set_xlabel('Elements (N)')
ax[1].set_ylabel('H10 Norm')
ax[1].set_title('Convergence of H10 Norm')
ax[1].legend(loc = "lower left")

ax[0].grid(True, which='both', linestyle='-', linewidth=1)
ax[1].grid(True, which='both', linestyle='-', linewidth=1)

plt.show()