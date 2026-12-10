import numpy as np
from basisFunctions import *

p = 3;
nodes, weights = lobatto_quad(p);
plot_lagrange_basis(nodes)