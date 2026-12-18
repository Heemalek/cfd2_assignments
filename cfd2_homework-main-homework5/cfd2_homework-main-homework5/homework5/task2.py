import numpy as np
from matplotlib import pyplot as plt
from basisFunctions import *

p = 3
nodes_1d, weights_1d = lobatto_quad(p)
xnodes = np.tile(nodes_1d, (p+1,1)).flatten()
ynodes = np.tile(nodes_1d, (p+1,1)).T.flatten()
coefficients = np.sin(np.pi*xnodes)*np.cos(.5*np.pi*ynodes)

plotcoords_1d = np.linspace(-1,1,101)
xcoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).flatten()
ycoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).T.flatten()
nFuncs = (p+1)**2
hx = np.tile(lagrange_basis(nodes_1d, xcoords), (p+1,1)).reshape(nFuncs, -1)
hy = np.tile(lagrange_basis(nodes_1d, ycoords), (1,p+1)).reshape(nFuncs, -1)
interpolation = np.sum(hx*hy*coefficients[:, np.newaxis],axis=0)

plt.figure(figsize=(6, 5))
plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                ycoords.reshape(plotcoords_1d.shape[0], -1), 
                interpolation.reshape(plotcoords_1d.shape[0], -1),
                vmin=-1, vmax=1) 
plt.colorbar(ticks=[-1, 0, 1])
plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
plt.plot([-1,1],[1,1], color='black', linewidth=1)
plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
plt.plot([1,1],[-1,1], color='black', linewidth=1)
plt.scatter(xnodes, ynodes, color='black', marker='o', s=10)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.xticks([-1, 0, 1])           
plt.yticks([-1, 0, 1])
plt.show()