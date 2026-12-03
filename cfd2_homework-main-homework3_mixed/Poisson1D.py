import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# -------------------------------------------------------
# 0. Gauss-Lobatto class: GLL points and weights
# -------------------------------------------------------
class GaussLobatto():
    def __init__(self) -> None:
        pass

    def GLLNodes(self, Np):
        """
        Compute the Np Gauss-Lobatto-Legendre nodes in [-1, 1].
        Parameters:
            Np : number of GLL nodes. You always have polynomial degree + 1 nodes per element.
        returns: 
            xi : array of GLL nodes of size Np
        """
        c = np.zeros(Np);
        c[-1] = 1;
        roots = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(c));
        nodes = np.concatenate(([-1], roots, [1]));
        return np.real(nodes);

    def GaussNodes(self, Np):
        """
        Compute the Np Gauss nodes in (-1, 1).
        Parameters:
            Np : number of Gauss nodes. You always have polynomial degree + 1 nodes per element.
        returns: 
            xi : array of Gauss nodes of size Np
        """
        c = np.zeros(Np+2);
        c[-1] = 1;
        roots = np.polynomial.legendre.legroots(np.polynomial.legendre.legder(c));
        nodes = roots;
        return np.real(nodes);

    def GLLWeights(self, GLnodes):
        """
        Compute the GLL integration weights for nodes GLnodes.
        Parameters:
            GLnodes : array of GLL nodes
        returns: 
            w : array of GLL weights same size as GLnodes
        """
        Np = GLnodes.shape[0];
        A = np.ones((Np, Np));
        for i in np.arange(1, Np):
            A[i, :] = GLnodes**i;
        B = np.zeros(Np);
        for i in np.arange(0, Np):
            B[i] = (GLnodes[-1]**(i+1) - GLnodes[0]**(i+1))/(i+1);
        w = np.linalg.solve(A, B);
        return w;

# -------------------------------------------------------
# 1. Basis functions: Lagrange basis over [-1, 1]
# -------------------------------------------------------
class LagrangeBasis1D:
    def __init__(self) -> None:
        pass

    def LagrangeBasis(self, i, GLnodes, xi):
        """
        Compute the i^th Lagrange basis function for node i at points xi.
        Parameters:
            i : index of the basis function
            GLnodes : array of GLL nodes to construct the basis
            xi : points where to evaluate the basis function
        returns:
            l : values of the i^th Lagrange basis function at points xi
        """
        l = np.ones_like(xi);
        for j in np.arange(GLnodes.shape[0]):
            if i != j:
                l *= (xi - GLnodes[j])/(GLnodes[i] - GLnodes[j]);
        return l;

    def ddx_LagrangeBasis(self, i, GLnodes, xi):
        """
        Compute the derivative of the i^th Lagrange basis function.
        Parameters:
            i : index of the basis function
            GLnodes : array of GLL nodes to construct the basis
            xi : points where to evaluate the derivative
        returns:
            lPrime : values of the derivative of the i^th Lagrange basis function at points xi
        """
        lPrime = np.zeros_like(xi);
        for m in np.arange(GLnodes.shape[0]):
            if i != m:
                t = np.ones_like(xi);
                for j in np.arange(GLnodes.shape[0]):
                    if i != j and j != m:
                        t *= (xi - GLnodes[j])/(GLnodes[i] - GLnodes[j]);
                lPrime += 1/(GLnodes[i] - GLnodes[m])*t;
        return lPrime;

    def evaluateLagrangeBasis(self, GLnodes, xi):
        """
        Evaluate all Lagrange basis functions at points xi.
        Parameters:
            GLnodes : array of GLL nodes to construct the basis
            xi : points where to evaluate the basis functions
        returns:
            psi : array of shape (number of basis functions, number of xi points) with basis function values
        """
        psi = np.zeros((GLnodes.shape[0], xi.shape[0]), dtype = float);
        for i in np.arange(GLnodes.shape[0]):
            psi[i, ...] = self.LagrangeBasis(i, GLnodes, xi);
        return psi;


    def evaluate_ddx_LagrangeBasis(self, GLnodes, xi):
        """
        Evaluate the derivatives of all Lagrange basis functions at points xi.
        Parameters:
            GLnodes : array of GLL nodes to construct the basis
            xi : points where to evaluate the derivatives
        returns:
            dpsi : array of shape (number of basis functions, number of xi points) with derivative values
        """
        dpsi = np.zeros((GLnodes.shape[0], xi.shape[0]), dtype = float);
        for i in np.arange(GLnodes.shape[0]):
            dpsi[i, ...] = self.ddx_LagrangeBasis(i, GLnodes, xi);
        return dpsi;

# -------------------------------------------------------
# 2. Mesh class: domain divided into N elements
# -------------------------------------------------------
class Mesh1D:
    def __init__(self, element_boundaries, p, q):
        """Initialize the 1D mesh over domain [x0, x1].
        Parameters:
            element_boundaries : array of element boundaries (size N + 1)
            p : polynomial degree of H1 basis functions in each element
            q : polynomial degree of L2 basis functions in each element
        """
        self.element_boundaries = element_boundaries;
        self.N = len(element_boundaries) - 1;
        self.p = p;
        self.q = q;
        self.elevated_p = max(p, q) + 2;
        self.mesh1D();

    def get_mapping(self, xi, i):
        """
        Map reference coordinate xi in [-1, 1] to physical element i.
        Parameters:
            xi : reference coordinates in [-1, 1]
            i : element index
        returns: 
            global_coords : physical domain coordinates in element i
        """
        left_boundary, right_boundary = self.element_boundaries[i], self.element_boundaries[i + 1];
        control_points = ((1-self.GLnodes)/2)*left_boundary + ((self.GLnodes+1)/2)*right_boundary; 
        local_basis_eval = self.basis.evaluateLagrangeBasis(self.GLnodes, xi);
        global_coords = local_basis_eval.T @ control_points;
        return global_coords;

    def get_J(self, xi, i):
        """Jacobian of the mapping.
        Parameters:
            xi : reference coordinates in [-1, 1]
            i : element index
        returns: 
            J : Jacobian of the mapping in element i
        """
        left_boundary, right_boundary = self.element_boundaries[i], self.element_boundaries[i + 1];
        control_points = ((1-self.GLnodes)/2)*left_boundary + ((self.GLnodes+1)/2)*right_boundary;
        local_basis_ddx_eval = self.basis.evaluate_ddx_LagrangeBasis(self.GLnodes, xi);
        J_eval = local_basis_ddx_eval.T @ control_points;
        return J_eval;

    def mesh1D(self):
        """Generate the 1D mesh with GLL nodes, weights, and Jacobians."""
        GLL = GaussLobatto();
        self.GLnodes = GLL.GLLNodes(self.p + 1);
        self.Gaussnodes = GLL.GaussNodes(self.q + 1);
        self.w = GLL.GLLWeights(self.GLnodes);
        self.elevated_GLnodes = GLL.GLLNodes(self.elevated_p + 1);
        self.elevated_w = GLL.GLLWeights(self.elevated_GLnodes);

        self.x = np.zeros((self.N, self.p + 1), dtype = float);
        self.J = np.zeros((self.N, self.p + 1), dtype = float);
        self.elevated_x = np.zeros((self.N, self.elevated_p + 1), dtype = float);
        self.elevated_J = np.zeros((self.N, self.elevated_p + 1), dtype = float);
        self.basis = LagrangeBasis1D(); 
        for i in np.arange(self.N):
            self.x[i, ...] = self.get_mapping(self.GLnodes, i);
            self.J[i, ...] = self.get_J(self.GLnodes, i);
            self.elevated_x[i, ...] = self.get_mapping(self.elevated_GLnodes, i);
            self.elevated_J[i, ...] = self.get_J(self.elevated_GLnodes, i);
        return 0;

    def elevated_evaluation(self, basis = 'H1'):
        """
        Evaluate basis functions and their derivatives in physical space at elevated order.
        returns:
            psi_phy : sparse block diagonal matrix of basis functions in physical space
            dpsi_phy : sparse block diagonal matrix of basis functions derivatives in physical space
        """
        if basis == 'H1':
            psi_ref = self.basis.evaluateLagrangeBasis(self.GLnodes, self.elevated_GLnodes).T;
            dpsi_ref = self.basis.evaluate_ddx_LagrangeBasis(self.GLnodes, self.elevated_GLnodes).T;
        elif basis == 'L2':
            psi_ref = self.basis.evaluateLagrangeBasis(self.Gaussnodes, self.elevated_GLnodes).T;
            dpsi_ref = self.basis.evaluate_ddx_LagrangeBasis(self.Gaussnodes, self.elevated_GLnodes).T;
        psi_phy = np.zeros((self.N, psi_ref.shape[0], psi_ref.shape[1]), dtype = float);
        dpsi_phy = np.zeros((self.N, dpsi_ref.shape[0], dpsi_ref.shape[1]), dtype = float);
        for i in np.arange(self.N):
            psi_phy[i, ...] = psi_ref;
            # dpsi_phy[i, ...] = np.tile(1./self.elevated_J[i, :], (self.p+1, 1)).T * dpsi_ref;
        psi_phy = sp.block_diag(psi_phy, format = 'csr');
        # dpsi_phy = sp.block_diag(dpsi_phy, format = 'csr');
        return psi_phy #, dpsi_phy;

# -------------------------------------------------------
# 3. Global assembly for Poisson equation
# -------------------------------------------------------
class PoissonSpectralElement1D:
    def __init__(self, mesh: Mesh1D, leftBCtype: str, leftBCvalue: float, rightBCtype: str, rightBCvalue: float) -> None:
        """Initialize the Poisson solver with the given mesh.
        Parameters:
            mesh : Mesh1D object defining the spatial discretization
            leftBCtype : type of left boundary condition ('Essential' or 'Natural')
            leftBCvalue : value of the left boundary condition
            rightBCtype : type of right boundary condition ('Essential' or 'Natural')
            rightBCvalue : value of the right boundary condition
        """
        self.mesh = mesh

        assert leftBCtype in ['Essential', 'Natural'], "leftBCtype must be 'Essential' or 'Natural'"
        assert rightBCtype in ['Essential', 'Natural'], "rightBCtype must be 'Essential' or 'Natural'"
        self.leftBCtype = leftBCtype
        self.leftBCvalue = leftBCvalue
        self.rightBCtype = rightBCtype
        self.rightBCvalue = rightBCvalue

    def assemble_elementwise(self, f_func):
        """
        Assemble the element stiffness matrices and load vectors.
        Parameters:
            f_func : function defining the right-hand side of the Poisson equation
            alpha_func : function defining the variable coefficient alpha(x) in the Poisson equation
            c : convection coefficient. Set to 0 for Poisson equation; non-zero for convection-diffusion.
        returns: 
            Ke : element stiffness matrices of shape (N, p+1, p+1)
            Fe : element load vectors of shape (N, p+1)
        """
        Np = self.mesh.p + 1;
        Nq = self.mesh.q + 1;
        self.Ke00 = np.zeros((self.mesh.N, Np, Np), dtype = float);
        self.Ke01 = np.zeros((self.mesh.N, Np, Nq), dtype = float);
        self.Fe = np.zeros((self.mesh.N, Nq), dtype = float);

        for e in np.arange(self.mesh.N):
            # Evaluate basis functions and their derivatives at GLL points [-1, 1]
            psi_H1 = self.mesh.basis.evaluateLagrangeBasis(self.mesh.GLnodes, self.mesh.GLnodes);
            dpsi_H1 = self.mesh.basis.evaluate_ddx_LagrangeBasis(self.mesh.GLnodes, self.mesh.GLnodes);
            phi_L2 = self.mesh.basis.evaluateLagrangeBasis(self.mesh.Gaussnodes, self.mesh.GLnodes);

            # Element stiffness matrix
            for i in np.arange(Np): 
                for j in np.arange(Np):
                    self.Ke00[e, i, j] = np.sum(psi_H1[i, :] * psi_H1[j, :] * self.mesh.w * self.mesh.J[e, :]);
                for k in np.arange(Nq):
                    self.Ke01[e, i, k] = np.sum((1/self.mesh.J[e, :])*dpsi_H1[i, :] * phi_L2[k, :] * self.mesh.w * self.mesh.J[e, :]);
                    
            # Element load vector
            f_e = f_func(self.mesh.x[e, :]);
            for i in np.arange(Nq):
                self.Fe[e, i] = np.sum(phi_L2[i, :] * f_e * self.mesh.w * self.mesh.J[e, :]);
        
        return 0;

    def gluing_matrix(self):
        """
        Construct the gluing matrix to enforce continuity between elements.
        returns:
            G : gluing matrix of shape (N+1, N*(p+1))
            constraints : zero vector of size N+1
        """

        glue_left_indices = (self.mesh.p + 1)*np.arange(1,self.mesh.N);
        glue_right_indices = self.mesh.p + (self.mesh.p + 1)*np.arange(self.mesh.N-1);
        glue_constraint_indices = np.tile(np.arange(self.mesh.N - 1), 2);
        
        BC_dof_indices = np.array([], dtype=int);
        BC_constraint_indices = np.array([], dtype=int);
        BC_values = np.array([], dtype=float);

        if self.leftBCtype == 'Essential':
            BC_dof_indices = np.append( BC_dof_indices, 0 );
            BC_constraint_indices = np.append( BC_constraint_indices, self.mesh.N - 1 + len(BC_constraint_indices) );
            BC_values = np.append( BC_values, self.leftBCvalue );

        if self.rightBCtype == 'Essential':
            BC_dof_indices = np.append( BC_dof_indices, (self.mesh.N)*(self.mesh.p + 1) - 1 );
            BC_constraint_indices = np.append( BC_constraint_indices, self.mesh.N - 1 + len(BC_constraint_indices) );
            BC_values = np.append( BC_values, self.rightBCvalue );
        
        # idx_j: columns (DOFs), idx_i: rows (constraints), values: corresponding values
        idx_j = np.concatenate(( glue_left_indices, glue_right_indices, BC_dof_indices ));
        idx_i = np.concatenate(( glue_constraint_indices, BC_constraint_indices ));
        values = np.concatenate(( np.ones(glue_left_indices.shape[0]), -np.ones(glue_right_indices.shape[0]), np.ones(BC_dof_indices.shape[0]) ));
        
        G = sp.csr_matrix(( values, (idx_i, idx_j)), shape = (glue_left_indices.shape[0] + BC_dof_indices.shape[0], self.mesh.N*(self.mesh.p + 1) ));
        
        # Right hand side vector for constraints
        constraints = np.concatenate(( np.zeros(self.mesh.N - 1), BC_values ));

        return G, constraints;


    def assemble_global_system_and_solve(self):
        """
        Assemble the global system and solve the Poisson equation.
        returns:
            u : solution vector of size N*(p+1)
        """

        # Assemble global stiffness matrix K and load vector F
        K00 = sp.block_diag(self.Ke00, format = 'csr');
        K10 = sp.block_diag(self.Ke01, format = 'csr').T;
        F0 = np.zeros(K00.shape[0], dtype = float);
        F1 = self.Fe.flatten();

        # Construct gluing matrix and constraints
        G, constraints = self.gluing_matrix();

        if self.leftBCtype == 'Natural':
            F0[0] -= self.leftBCvalue;
        if self.rightBCtype == 'Natural':
            F0[-1] += self.rightBCvalue;

        # Assemble and solve the global system Laplacian @ sol = source
        Laplacian = sp.bmat([[K00, K10.T, G.T], \
                             [K10, None, None], \
                             [G, None, None]], format = 'csr');
        source = np.concatenate((F0, -F1, constraints));
        sol = spla.spsolve(Laplacian, source);

        # Extract solution
        self.u = sol[self.mesh.N*(self.mesh.p + 1):self.mesh.N*(self.mesh.p + 1) + self.mesh.N*(self.mesh.q + 1)];
        self.sigma = sol[:self.mesh.N*(self.mesh.p + 1)];
        return self.u, self.sigma;
