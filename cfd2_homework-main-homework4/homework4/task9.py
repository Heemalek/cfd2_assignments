import numpy as np
from basisFunctions import *

target_func = lambda x: np.sin(np.pi*x);
xi = np.linspace(-1,1,101);
p = 5;

nodes, weights = lobatto_quad(p);
g = target_func(nodes);
h = lagrange_basis(nodes, x=xi);
approx = h.T.dot(g);

fig = plt.figure();
ax = fig.add_subplot(111);
ymin = min(np.min(approx), -1);
ymax = max(np.max(approx), 1);
ylim = [ymin-.05*(ymax-ymin),ymax+.05*(ymax-ymin)];
for i in nodes:
    ax.plot([i, i], ylim, linestyle='--', color=(0.2,0.2,0.2,0.2), linewidth=0.8);
ax.plot([-1,1], [0,0], linestyle='--', color=(0.2,0.2,0.2,0.2), linewidth=0.8);
ax.plot(xi, target_func(xi), linestyle='-', color='blue', linewidth=1.6, label=r'$g^\star$');
ax.plot(xi,approx, linestyle='-', color='red', linewidth=1.6, label=r'$g^h$');
ax.set_xlim([-1, 1]);
ax.set_ylim(ylim);
ax.set_xlabel(r"$\xi$");
ax.legend(bbox_to_anchor = (0., 1.01, 1., .1), ncol=2, mode = 'expand', borderaxespad = 0.);
plt.show();