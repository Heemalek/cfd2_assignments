import numpy as np
import matplotlib.pyplot as plt

from Poisson1D import Mesh1D, PoissonSpectralElement1D

x0 = 0.0  # domain start
x1 = 1.0  # domain end
N = 100
p = 2 
q = 0

f_func = lambda x: 4*np.pi**2 * np.sin(2*np.pi * x);
u_exact = lambda x: np.sin(2*np.pi * x);
sigma_exact = lambda x: 2*np.pi * np.cos(2*np.pi * x);

leftBCtype = 'Natural'   # 'Essential' or 'Natural'
leftBCvalue = 0.
rightBCtype = 'Natural' # 'Essential' or 'Natural'
rightBCvalue = 0.

element_boundaries = np.linspace(x0, x1, N + 1);

mesh = Mesh1D(element_boundaries = element_boundaries, p = p, q = q);
solver = PoissonSpectralElement1D(mesh, leftBCtype = leftBCtype, leftBCvalue = leftBCvalue, rightBCtype = rightBCtype, rightBCvalue = rightBCvalue);
solver.assemble_elementwise(f_func);
u, sigma = solver.assemble_global_system_and_solve();

psi_H1 = mesh.elevated_evaluation(basis = 'H1');
psi_L2 = mesh.elevated_evaluation(basis = 'L2');
u_reconstructed = psi_L2 @ u;
sigma_reconstructed = psi_H1 @ sigma;

fig = plt.figure();
ax = fig.add_subplot(111);
ax.plot(mesh.elevated_x.flatten(), u_reconstructed.flatten(), label = r'$u$');
ax.plot(mesh.elevated_x.flatten(), u_exact(mesh.elevated_x.flatten()), label = r'$u_{exact}$');
ax.set_xlabel(r'$x$');
ax.set_ylabel(r'$u(x)$');
ax.legend(bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left',
            ncol = 3, mode = 'expand', borderaxespad = 0.);

fig = plt.figure();
ax = fig.add_subplot(111);
ax.plot(mesh.elevated_x.flatten(), sigma_reconstructed.flatten(), label = r'$\sigma$');
ax.plot(mesh.elevated_x.flatten(), sigma_exact(mesh.elevated_x.flatten()), label = r'$\sigma_{exact}$');
ax.set_xlabel(r'$x$');
ax.set_ylabel(r'$\sigma(x)$');
ax.legend(bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left',
            ncol = 3, mode = 'expand', borderaxespad = 0.);

plt.show();