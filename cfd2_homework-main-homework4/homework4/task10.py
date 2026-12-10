import numpy as np
from basisFunctions import *

target_func = lambda x: np.sin(np.pi*x);
dxi_target_func = lambda x: np.pi*np.cos(np.pi*x);
p = 5;
xi = np.linspace(-1,1,101);

nodes, weights = lobatto_quad(p);
g = target_func(nodes);
# define f coefficients as function of g coefficients
f = None;
if f is None:
    raise NotImplementedError("Please implement the computation of f coefficients in terms of g coefficients.")
e = edge_basis(nodes, x=xi);
approx = e.T.dot(f);

fig = plt.figure();
ax = fig.add_subplot(111);
ymin = min(np.min(approx), -np.pi);
ymax = max(np.max(approx), np.pi);
ylim = [ymin-.05*(ymax-ymin),ymax+.05*(ymax-ymin)];
for i in nodes:
    ax.plot([i, i], ylim, linestyle='--', color=(0.2,0.2,0.2,0.2), linewidth=0.8);
ax.plot([-1,1], [0,0], linestyle='--', color=(0.2,0.2,0.2,0.2), linewidth=0.8);
ax.plot(xi, dxi_target_func(xi), linestyle='-', color='blue', linewidth=1.6, label=r'$\partial_{\xi}g^\star$');
ax.plot(xi,approx, linestyle='-', color='red', linewidth=1.6, label=r'$f^h$');
ax.set_xlim([-1, 1]);
ax.set_ylim(ylim);
ax.set_xlabel(r"$\xi$");
ax.legend(bbox_to_anchor = (0., 1.01, 1., .1), ncol=2, mode = 'expand', borderaxespad = 0.);
plt.show();