import numpy as np
import matplotlib.pyplot as plt

from Poisson1D import Mesh1D, PoissonSpectralElement1D

x0 = 0.0  # domain start
x1 = 1.0  # domain end
N = 1
p = 6
q = 4
element_boundaries = np.linspace(x0, x1, N + 1);

mesh = Mesh1D(element_boundaries = element_boundaries, p = p, q = q);

print('Gauss-Lobatto-Legendre weights:');
print(mesh.w);

fig = plt.figure();
ax = fig.add_subplot(111);
ax.plot(mesh.GLnodes, np.zeros_like(mesh.GLnodes), label = 'GLL nodes', marker = 'o', linestyle = 'None');
ax.plot(mesh.Gaussnodes, np.zeros_like(mesh.Gaussnodes), label = 'Gauss nodes', marker = 'x', linestyle = 'None');
ax.legend(bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left',
            ncol = 3, mode = 'expand', borderaxespad = 0.);
ax.set_xlabel(r'$\xi$');
plt.show();