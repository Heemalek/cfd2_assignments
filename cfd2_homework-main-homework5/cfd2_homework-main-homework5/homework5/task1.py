import numpy as np
from matplotlib import pyplot as plt
from basisFunctions import *

p = 3
nodes_1d, weights_1d = lobatto_quad(p)
xnodes = np.tile(nodes_1d, (p+1,1)).flatten()
ynodes = np.tile(nodes_1d, (p+1,1)).T.flatten()

plt.figure(figsize=(5, 5))
plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
plt.plot([-1,1],[1,1], color='black', linewidth=1)
plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
plt.plot([1,1],[-1,1], color='black', linewidth=1)
plt.scatter(xnodes, ynodes, color='black', marker='o', s=10)
for xnode, ynode, num in zip(xnodes, ynodes, np.arange(xnodes.shape[0])):
    plt.text(xnode+0.05, ynode+0.05, str(num), color='blue', fontsize=12, ha='center', va='center', alpha=.8)
plt.xlim(-1.2, 1.2)
plt.ylim(-1.2, 1.2)
plt.xticks([-1, 0, 1])           
plt.yticks([-1, 0, 1])
plt.show()