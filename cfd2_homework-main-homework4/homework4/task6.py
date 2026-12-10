import numpy as np
from basisFunctions import *

p = 3;
nodes, weights = lobatto_quad(p);

output = np.zeros((p,p))

for segment in np.arange(p):
    xi_parent_im1 = nodes[segment];
    xi_parent_i = nodes[segment+1];
    xi_segment = xi_parent_im1*(np.ones_like(nodes)-nodes)/2 + xi_parent_i*(np.ones_like(nodes)+nodes)/2;
    w_segment = (xi_parent_i-xi_parent_im1)*weights/2;
    e = edge_basis(nodes, x=xi_segment);
    output[:,segment] = np.sum(e*np.tile(w_segment, (p, 1)),axis=1);

print(output);