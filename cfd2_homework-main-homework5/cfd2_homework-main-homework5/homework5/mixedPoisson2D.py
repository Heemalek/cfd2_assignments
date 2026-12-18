import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from matplotlib import pyplot as plt
from basisFunctions import *

def mixedPoisson2D(px_sigmax, py_sigmax, px_sigmay, py_sigmay, px_u, py_u, \
                   left_boundary, right_boundary, bottom_boundary, top_boundary, \
                   u_func, dx_u_func, dy_u_func, nabla_u_func):

    # nodes and quadrature
    sigmax_xnodes, _ = lobatto_quad(px_sigmax)
    sigmax_ynodes, sigmax_yweights = gauss_quad(py_sigmax+1)
    sigmay_xnodes, sigmay_xweights = gauss_quad(px_sigmay+1)
    sigmay_ynodes, _ = lobatto_quad(py_sigmay)
    u_xnodes, _ = gauss_quad(px_u+1)
    u_ynodes, _ = gauss_quad(py_u+1)

    pmax = max(px_sigmax, py_sigmax, px_sigmay, py_sigmay, px_u, py_u)
    quad_1dnodes, quad_1dweights = lobatto_quad(pmax)
    quad_xnodes = np.tile(quad_1dnodes, (pmax+1,1)).flatten()
    quad_ynodes = np.tile(quad_1dnodes, (pmax+1,1)).T.flatten()
    quad_weights = np.tile(quad_1dweights, (pmax+1,1)).flatten() * np.tile(quad_1dweights, (pmax+1,1)).T.flatten()

    # incidence matrices
    gradx_matrix = np.zeros((px_sigmax*(py_sigmax+1), (px_sigmax+1)*(py_sigmax+1)))
    for i in range(px_sigmax):
        for j in range(py_sigmax+1):
            gradx_matrix[i+j*px_sigmax,i  +j*(px_sigmax+1)] = -1
            gradx_matrix[i+j*px_sigmax,i+1+j*(px_sigmax+1)] = 1
    grady_matrix = np.zeros(((px_sigmay+1)*py_sigmay, (px_sigmay+1)*(py_sigmay+1)))
    for i in range(px_sigmay+1):
        for j in range(py_sigmay):
            grady_matrix[i+j*(px_sigmay+1),i+ j   *(px_sigmay+1)] = -1
            grady_matrix[i+j*(px_sigmay+1),i+(j+1)*(px_sigmay+1)] = 1

    # function evaluations
    sigmax_nFuncs = (px_sigmax+1)*(py_sigmax+1)
    sigmax_x = np.tile(lagrange_basis(sigmax_xnodes, quad_xnodes), (py_sigmax+1,1)).reshape(sigmax_nFuncs, -1)
    sigmax_y = np.tile(lagrange_basis(sigmax_ynodes, quad_ynodes), (1,px_sigmax+1)).reshape(sigmax_nFuncs, -1)
    sigmax_basis = sigmax_x*sigmax_y

    sigmay_nFuncs = (px_sigmay+1)*(py_sigmay+1)
    sigmay_x = np.tile(lagrange_basis(sigmay_xnodes, quad_xnodes), (py_sigmay+1,1)).reshape(sigmay_nFuncs, -1)
    sigmay_y = np.tile(lagrange_basis(sigmay_ynodes, quad_ynodes), (1,px_sigmay+1)).reshape(sigmay_nFuncs, -1)
    sigmay_basis = sigmay_x*sigmay_y

    u_nFuncs = (px_u+1)*(py_u+1)
    u_x = np.tile(lagrange_basis(u_xnodes, quad_xnodes), (py_u+1,1)).reshape(u_nFuncs, -1)
    u_y = np.tile(lagrange_basis(u_ynodes, quad_ynodes), (1,px_u+1)).reshape(u_nFuncs, -1)
    u_basis = u_x*u_y

    dx_sigmax_nFuncs = px_sigmax*(py_sigmax+1)
    dx_sigmax_x = np.tile(edge_basis(sigmax_xnodes, quad_xnodes), (py_sigmax+1,1)).reshape(dx_sigmax_nFuncs, -1)
    dx_sigmax_y = np.tile(lagrange_basis(sigmax_ynodes, quad_ynodes), (1,px_sigmax)).reshape(dx_sigmax_nFuncs, -1)
    dx_sigmax_basis = dx_sigmax_x*dx_sigmax_y

    dy_sigmay_nFuncs = (px_sigmay+1)*py_sigmay
    dy_sigmay_x = np.tile(lagrange_basis(sigmay_xnodes, quad_xnodes), (py_sigmay,1)).reshape(dy_sigmay_nFuncs, -1)
    dy_sigmay_y = np.tile(edge_basis(sigmay_ynodes, quad_ynodes), (1,px_sigmay+1)).reshape(dy_sigmay_nFuncs, -1)
    dy_sigmay_basis = dy_sigmay_x*dy_sigmay_y

    # boundary conditions
    essentialDofs1 = np.array([])
    essentialVals1 = np.array([])
    essentialDofs2 = np.array([])
    essentialVals2 = np.array([])
    rhs_sigma1 = np.zeros(sigmax_nFuncs)
    rhs_sigma2 = np.zeros(sigmay_nFuncs)
    if left_boundary == 'essential':
        dofs = (px_sigmax+1)*np.arange(0, (py_sigmax+1))
        dx_u_vals = dx_u_func(-1, sigmax_ynodes)
        essentialDofs1 = np.concatenate(( essentialDofs1, dofs ))
        essentialVals1 = np.concatenate(( essentialVals1, dx_u_vals ))
    elif left_boundary == 'natural':
        dofs = (px_sigmax+1)*np.arange(0, (py_sigmax+1))
        u_vals = u_func(-1, sigmax_ynodes)
        rhs_vals = np.sum(-lagrange_basis(sigmax_ynodes, sigmax_ynodes)*u_vals[np.newaxis,:]*sigmax_yweights[np.newaxis,:], axis=1)
        rhs_sigma1[dofs] = rhs_vals
    else:
        raise ValueError("left_boundary must be 'essential' or 'natural'")
    if right_boundary == 'essential':
        dofs = (px_sigmax+1)*np.arange(0, (py_sigmax+1)) + px_sigmax
        dx_u_vals = dx_u_func(1, sigmax_ynodes)
        essentialDofs1 = np.concatenate(( essentialDofs1, dofs ))
        essentialVals1 = np.concatenate(( essentialVals1, dx_u_vals ))
    elif right_boundary == 'natural':
        dofs = (px_sigmax+1)*np.arange(0, (py_sigmax+1)) + px_sigmax
        u_vals = u_func(1, sigmax_ynodes)
        rhs_vals = np.sum(lagrange_basis(sigmax_ynodes, sigmax_ynodes)*u_vals[np.newaxis,:]*sigmax_yweights[np.newaxis,:], axis=1)
        rhs_sigma1[dofs] = rhs_vals
    else:
        raise ValueError("right_boundary must be 'essential' or 'natural'") 
    if bottom_boundary == 'essential':
        dofs = np.arange(0, (px_sigmay+1))
        dy_u_vals = dy_u_func(sigmay_xnodes, -1)
        essentialDofs2 = np.concatenate(( essentialDofs2, dofs ))
        essentialVals2 = np.concatenate(( essentialVals2, dy_u_vals ))
    elif bottom_boundary == 'natural':
        dofs = np.arange(0, (px_sigmay+1))
        u_vals = u_func(sigmay_xnodes,-1)
        rhs_vals = np.sum(-lagrange_basis(sigmay_xnodes, sigmay_xnodes)*u_vals[np.newaxis,:]*sigmay_xweights[np.newaxis,:], axis=1)
        rhs_sigma2[dofs] = rhs_vals
    else:
        raise ValueError("bottom_boundary must be 'essential' or 'natural'")
    if top_boundary == 'essential':
        dofs = np.arange(0, (px_sigmay+1)) + (px_sigmay+1)*py_sigmay
        dy_u_vals = dy_u_func(sigmay_xnodes, 1)
        essentialDofs2 = np.concatenate(( essentialDofs2, dofs ))
        essentialVals2 = np.concatenate(( essentialVals2, dy_u_vals ))
    elif top_boundary == 'natural':
        dofs = np.arange(0, (px_sigmay+1)) + (px_sigmay+1)*py_sigmay
        u_vals = u_func(sigmay_xnodes,1)
        rhs_vals = np.sum(lagrange_basis(sigmay_xnodes, sigmay_xnodes)*u_vals[np.newaxis,:]*sigmay_xweights[np.newaxis,:], axis=1)
        rhs_sigma2[dofs] = rhs_vals
    else:
        raise ValueError("top_boundary must be 'essential' or 'natural'")

    # forcing
    f = nabla_u_func(quad_xnodes, quad_ynodes)
    F = np.sum(u_basis*f[np.newaxis,:]*quad_weights[np.newaxis,:], axis=1)

    # matrices and solve
    G1 = sp.csr_matrix(( np.ones(essentialDofs1.shape[0]), (np.arange(essentialDofs1.shape[0]), essentialDofs1)), shape = (essentialDofs1.shape[0], sigmax_nFuncs))
    G2 = sp.csr_matrix(( np.ones(essentialDofs2.shape[0]), (np.arange(essentialDofs2.shape[0]), essentialDofs2)), shape = (essentialDofs2.shape[0], sigmay_nFuncs))
    A11 = np.sum(sigmax_basis[:,np.newaxis,:]*sigmax_basis[np.newaxis,:,:]*quad_weights[np.newaxis,np.newaxis,:],axis=2)
    A22 = np.sum(sigmay_basis[:,np.newaxis,:]*sigmay_basis[np.newaxis,:,:]*quad_weights[np.newaxis,np.newaxis,:],axis=2)
    B1 = gradx_matrix.T.dot(np.sum(dx_sigmax_basis[:,np.newaxis,:]*u_basis[np.newaxis,:,:]*quad_weights[np.newaxis,np.newaxis,:],axis=2))
    B2 = grady_matrix.T.dot(np.sum(dy_sigmay_basis[:,np.newaxis,:]*u_basis[np.newaxis,:,:]*quad_weights[np.newaxis,np.newaxis,:],axis=2))

    K = sp.bmat([[A11, None, B1, G1.T, None], \
                [None, A22, B2, None, G2.T], \
                [B1.T, B2.T, None, None, None], \
                [G1, None, None, None, None], \
                [None, G2, None, None, None ]], format = 'csr')
    b = np.concatenate((rhs_sigma1, rhs_sigma2, F, essentialVals1, essentialVals2))

    sol = spla.spsolve(K, b);
    sigmax_coefficients = sol[:sigmax_nFuncs]
    sigmay_coefficients = sol[sigmax_nFuncs:sigmax_nFuncs+sigmay_nFuncs]
    u_coefficients = sol[sigmax_nFuncs+sigmay_nFuncs:sigmax_nFuncs+sigmay_nFuncs+u_nFuncs]

    # evaluate for plotting
    plotcoords_1d = np.linspace(-1,1,101)
    xcoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).flatten()
    ycoords = np.tile(plotcoords_1d, (plotcoords_1d.shape[0],1)).T.flatten()
    sigmax_x = np.tile(lagrange_basis(sigmax_xnodes, xcoords), (py_sigmax+1,1)).reshape(sigmax_nFuncs, -1)
    sigmax_y = np.tile(lagrange_basis(sigmax_ynodes, ycoords), (1,px_sigmax+1)).reshape(sigmax_nFuncs, -1)
    sigmax_interpolation = np.sum(sigmax_x*sigmax_y*sigmax_coefficients[:, np.newaxis],axis=0)
    sigmay_x = np.tile(lagrange_basis(sigmay_xnodes, xcoords), (py_sigmay+1,1)).reshape(sigmay_nFuncs, -1)
    sigmay_y = np.tile(lagrange_basis(sigmay_ynodes, ycoords), (1,px_sigmay+1)).reshape(sigmay_nFuncs, -1)
    sigmay_interpolation = np.sum(sigmay_x*sigmay_y*sigmay_coefficients[:, np.newaxis],axis=0)
    u_x = np.tile(lagrange_basis(u_xnodes, xcoords), (py_u+1,1)).reshape(u_nFuncs, -1)
    u_y = np.tile(lagrange_basis(u_ynodes, ycoords), (1,px_u+1)).reshape(u_nFuncs, -1)
    u_interpolation = np.sum(u_x*u_y*u_coefficients[:, np.newaxis],axis=0)

    # nodes for plotting
    plot_sigmax_xnodes = np.tile(sigmax_xnodes, (py_sigmax+1,1)).flatten()
    plot_sigmax_ynodes = np.tile(sigmax_ynodes, (px_sigmax+1,1)).T.flatten()
    plot_sigmay_xnodes = np.tile(sigmay_xnodes, (py_sigmay+1,1)).flatten()
    plot_sigmay_ynodes = np.tile(sigmay_ynodes, (px_sigmay+1,1)).T.flatten()
    plot_u_xnodes = np.tile(u_xnodes, (py_u+1,1)).flatten()
    plot_u_ynodes = np.tile(u_ynodes, (px_u+1,1)).T.flatten()

    # plotting
    plt.figure(figsize=(6, 5))
    plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                    ycoords.reshape(plotcoords_1d.shape[0], -1), 
                    sigmax_interpolation.reshape(plotcoords_1d.shape[0], -1)) 
    plt.colorbar()
    plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
    plt.plot([-1,1],[1,1], color='black', linewidth=1)
    plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
    plt.plot([1,1],[-1,1], color='black', linewidth=1)
    plt.scatter(plot_sigmax_xnodes, plot_sigmax_ynodes, color='black', marker='o', s=10)
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.xticks([-1, 0, 1])           
    plt.yticks([-1, 0, 1])
    plt.title(r'$\sigma_x$')
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                    ycoords.reshape(plotcoords_1d.shape[0], -1), 
                    sigmay_interpolation.reshape(plotcoords_1d.shape[0], -1)) 
    plt.colorbar()
    plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
    plt.plot([-1,1],[1,1], color='black', linewidth=1)
    plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
    plt.plot([1,1],[-1,1], color='black', linewidth=1)
    plt.scatter(plot_sigmay_xnodes, plot_sigmay_ynodes, color='black', marker='o', s=10)
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.xticks([-1, 0, 1])           
    plt.yticks([-1, 0, 1])
    plt.title(r'$\sigma_y$')
    plt.show()

    plt.figure(figsize=(6, 5))
    plt.pcolormesh(xcoords.reshape(plotcoords_1d.shape[0], -1), 
                    ycoords.reshape(plotcoords_1d.shape[0], -1), 
                    u_interpolation.reshape(plotcoords_1d.shape[0], -1)) 
    plt.colorbar()
    plt.plot([-1,1],[-1,-1], color='black', linewidth=1)
    plt.plot([-1,1],[1,1], color='black', linewidth=1)
    plt.plot([-1,-1],[-1,1], color='black', linewidth=1)
    plt.plot([1,1],[-1,1], color='black', linewidth=1)
    plt.scatter(plot_u_xnodes, plot_u_ynodes, color='black', marker='o', s=10)
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)
    plt.xticks([-1, 0, 1])           
    plt.yticks([-1, 0, 1])
    plt.title(r'$u$')
    plt.show()

    return