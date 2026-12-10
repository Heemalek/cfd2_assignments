import numpy as np
from basisFunctions import *

p = 3;
nodes, weights = lobatto_quad(p);
h = lagrange_basis(nodes, x=nodes);
print(h[:,1:]-h[:,:-1]);