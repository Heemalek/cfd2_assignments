import numpy as np
from matplotlib import pyplot as plt
from basisFunctions import *

plotcoords_1d = np.linspace(-1,1,101)
xcoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).flatten()
ycoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).T.flatten()
func = np.sin(np.pi*xcoords)*np.cos(.5*np.pi*ycoords)
gradx_func = np.pi*np.cos(np.pi*xcoords)*np.cos(.5*np.pi*ycoords)

plt.figure(figsize=(6, 5))
plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                ycoords.reshape(plotcoords_1d.shape[0], -1), 
                func.reshape(plotcoords_1d.shape[0], -1),
                vmin=-1, vmax=1) 
plt.colorbar(ticks=[-1, 0, 1])
plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
plt.plot([-1,1],[1,1], color='black', linewidth=1)
plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
plt.plot([1,1],[-1,1], color='black', linewidth=1)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.xticks([-1, 0, 1])           
plt.yticks([-1, 0, 1])
plt.title(r'function $\sin\left(\pi x\right)\cos\left(0.5\pi y\right)$')


plt.figure(figsize=(6, 5))
plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                ycoords.reshape(plotcoords_1d.shape[0], -1), 
                gradx_func.reshape(plotcoords_1d.shape[0], -1),
                vmin=-np.pi, vmax=np.pi)  
plt.colorbar(ticks=[-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
plt.plot([-1,1],[1,1], color='black', linewidth=1)
plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
plt.plot([1,1],[-1,1], color='black', linewidth=1)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.xticks([-1, 0, 1])           
plt.yticks([-1, 0, 1])
plt.title(r'$x$-gradient of $\sin\left(\pi x\right)\cos\left(0.5\pi y\right)$')
plt.show()