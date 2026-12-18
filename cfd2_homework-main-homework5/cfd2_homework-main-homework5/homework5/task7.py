import numpy as np
from mixedPoisson2D import mixedPoisson2D

# Define polynomial degrees for sigma_x, sigma_y, and u
px_sigmax = 6
py_sigmax = 5
px_sigmay = 5
py_sigmay = 6
px_u = 5
py_u = 5

# Define boundary conditions
left_boundary = 'essential'
right_boundary = 'essential'
bottom_boundary = 'essential'
top_boundary = 'essential'

# Define the exact solution and its derivatives
u_func = lambda x, y: np.sin(np.pi*x)*np.cos(.5*np.pi*y)
dx_u_func = lambda x, y: np.pi*np.cos(np.pi*x)*np.cos(.5*np.pi*y)
dy_u_func = lambda x, y: -.5*np.pi*np.sin(np.pi*x)*np.sin(.5*np.pi*y)
nabla_u_func = lambda x, y: -5/4 * np.pi**2 * np.sin(np.pi*x)*np.cos(.5*np.pi*y)

mixedPoisson2D(px_sigmax, py_sigmax, px_sigmay, py_sigmay, px_u, py_u, \
                   left_boundary, right_boundary, bottom_boundary, top_boundary, \
                   u_func, dx_u_func, dy_u_func, nabla_u_func)