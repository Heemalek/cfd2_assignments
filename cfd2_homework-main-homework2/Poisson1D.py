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
    def __init__(self, element_boundaries, p): #
        """Initialize the 1D mesh over domain [x0, x1].
            sets the variables you input the class with at start
            when calling Mesh1D, so for example 
            Mesh1D([0, 1], 2) will create a mesh with 
            one element from 0 to 1 and polynomial degree 2

        Parameters:
            element_boundaries : array of element boundaries (size N + 1)
            p : polynomial degree of basis functions in each element
        """
        self.element_boundaries = element_boundaries; 
        #inputs only exist when __init__ runs,
        #so they are saved to the class using self.
        self.N = len(element_boundaries) - 1; #number of elements
        self.p = p;
        self.elevated_p = p+2;
        self.mesh1D();

    # get_mapping and get_J are used in mesh1D, and use self.basis and self.GLnodes, 
    # which are set in mesh1D.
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
        # using 1-xi/2 and 1+xi/2 to map from [-1, 1] to [left_boundary, right_boundary],
        # then scales points inbetween to the element size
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
        # same as above
        control_points = ((1-self.GLnodes)/2)*left_boundary + ((self.GLnodes+1)/2)*right_boundary;
        local_basis_ddx_eval = self.basis.evaluate_ddx_LagrangeBasis(self.GLnodes, xi);
        J_eval = local_basis_ddx_eval.T @ control_points;
        return J_eval;

    def mesh1D(self):
        """Generate the 1D mesh with GLL nodes, weights, and Jacobians."""
        GLL = GaussLobatto();
        self.GLnodes = GLL.GLLNodes(self.p + 1);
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

    def elevated_evaluation(self):
        """
        Evaluate basis functions and their derivatives in physical space at elevated order.
        returns:
            psi_phy : sparse block diagonal matrix of basis functions in physical space
            dpsi_phy : sparse block diagonal matrix of basis functions derivatives in physical space
        """
        psi_ref = self.basis.evaluateLagrangeBasis(self.GLnodes, self.elevated_GLnodes).T;
        dpsi_ref = self.basis.evaluate_ddx_LagrangeBasis(self.GLnodes, self.elevated_GLnodes).T;
        psi_phy = np.zeros((self.N, psi_ref.shape[0], psi_ref.shape[1]), dtype = float);
        dpsi_phy = np.zeros((self.N, dpsi_ref.shape[0], dpsi_ref.shape[1]), dtype = float);
        for i in np.arange(self.N):
            psi_phy[i, ...] = psi_ref;
            dpsi_phy[i, ...] = np.tile(1./self.elevated_J[i, :], (self.p+1, 1)).T * dpsi_ref;
        psi_phy = sp.block_diag(psi_phy, format = 'csr');
        dpsi_phy = sp.block_diag(dpsi_phy, format = 'csr');
        return psi_phy, dpsi_phy;

    #

# -------------------------------------------------------
# 3. Global assembly for Poisson equation
# -------------------------------------------------------
class PoissonSpectralElement1D:
    def __init__(self, mesh: Mesh1D, leftBCtype: str, leftBCvalue: float, rightBCtype: str, rightBCvalue: float) -> None:
        """Initialize the Poisson solver with the given mesh.
        Parameters:
            mesh : Mesh1D object defining the spatial discretization
            leftBCtype : type of left boundary condition ('Dirichlet' or 'Neumann')
            leftBCvalue : value of the left boundary condition
            rightBCtype : type of right boundary condition ('Dirichlet' or 'Neumann')
            rightBCvalue : value of the right boundary condition
        """
        self.mesh = mesh 

        assert leftBCtype in ['Dirichlet', 'Neumann'], "leftBCtype must be 'Dirichlet' or 'Neumann'"
        assert rightBCtype in ['Dirichlet', 'Neumann'], "rightBCtype must be 'Dirichlet' or 'Neumann'"
        self.leftBCtype = leftBCtype
        self.leftBCvalue = leftBCvalue
        self.rightBCtype = rightBCtype
        self.rightBCvalue = rightBCvalue

    def assemble_elementwise(self, f_func, alpha_func = lambda x : 1):
        """
        Assemble the element stiffness matrices and load vectors.
        Parameters:
            f_func : function defining the right-hand side of the Poisson equation
            alpha_func : function defining the variable coefficient alpha(x) in the Poisson equation
        returns: 
            Ke : element stiffness matrices of shape (N, p+1, p+1)
            Fe : element load vectors of shape (N, p+1)
        """
        Np = self.mesh.p + 1;
        self.Ke = np.zeros((self.mesh.N, Np, Np), dtype = float);
        self.Fe = np.zeros((self.mesh.N, Np), dtype = float);

        for e in np.arange(self.mesh.N):
            # Evaluate basis functions and their derivatives at GLL points [-1, 1]
            psi = self.mesh.basis.evaluateLagrangeBasis(self.mesh.GLnodes, self.mesh.GLnodes);
            dpsi = self.mesh.basis.evaluate_ddx_LagrangeBasis(self.mesh.GLnodes, self.mesh.GLnodes);

            # Element stiffness matrix
            for i in np.arange(Np):
                for j in np.arange(Np):
                    self.Ke[e, i, j] = np.sum((1./self.mesh.J[e, :])*dpsi[i, :] * alpha_func(self.mesh.x[e, :]) * (1./self.mesh.J[e, :])*dpsi[j, :] * self.mesh.w * self.mesh.J[e, :]);

            # Element load vector
            f_e = f_func(self.mesh.x[e, :]);
            for i in np.arange(Np):
                self.Fe[e, i] = np.sum(psi[i, :] * f_e * self.mesh.w * self.mesh.J[e, :]);
        
        if self.leftBCtype == 'Neumann':
            self.Fe[0,0] = -alpha_func(self.mesh.x[0,0])*self.leftBCvalue;
        if self.rightBCtype == 'Neumann':
            self.Fe[-1,-1] = alpha_func(self.mesh.x[-1,-1])*self.rightBCvalue;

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

        if self.leftBCtype == 'Dirichlet':
            BC_dof_indices = np.append( BC_dof_indices, 0 );
            BC_constraint_indices = np.append( BC_constraint_indices, np.max(glue_constraint_indices)+1+len(BC_constraint_indices) );
            BC_values = np.append( BC_values, self.leftBCvalue );

        if self.rightBCtype == 'Dirichlet':
            BC_dof_indices = np.append( BC_dof_indices, (self.mesh.N)*(self.mesh.p + 1) - 1 );
            BC_constraint_indices = np.append( BC_constraint_indices, np.max(glue_constraint_indices)+1+len(BC_constraint_indices) );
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
        K = sp.block_diag(self.Ke, format = 'csr');
        F = self.Fe.flatten();

        # Construct gluing matrix and constraints
        G, constraints = self.gluing_matrix();

        # Assemble and solve the global system Laplacian @ sol = source
        Laplacian = sp.bmat([[K, G.T], [G, None]], format = 'csr');
        source = np.concatenate((F, constraints));
        sol = spla.spsolve(Laplacian, source);

        # Extract solution
        self.u = sol[:self.mesh.N*(self.mesh.p + 1)];
        return self.u;

    def computeL2norm(self, u_exact_func):
        """
        Compute the L2 norm of the error between the exact solution and the numerical solution.
        """
        u = self.assemble_global_system_and_solve()

        # mesh elevation for error computation
        psi, dpsi = self.mesh.elevated_evaluation();
        
        # Reconstructed solution at the elevated integration points, shape (N, elevated_p+1)
        u_reconstructed = (psi @ u).reshape((self.mesh.N, self.mesh.elevated_p+1));

        #task 3
    
        unsquarerooted_error_per_element = []
        for element in np.arange(self.mesh.N):
            """
            we look at the exact solution at the elevated x coordinates
            elevated coordinates are basically more points (p+3) in the element to get a more accurate error estimate
            compared to the original GLL points which are only p+1 points per element
            """

            nodes_in_element = self.mesh.elevated_x[element] #coordinates of elevated nodes
            WxJxSquared_error_at_nodes = []

            for index, node in enumerate(nodes_in_element):
                # node = the coordinate, index = (0, 1, 2, ...)
            
                exact_solution = u_exact_func(node)
                # u_reconstructed[element, index] gives the numerical solution at the elevated node
                squared_error_at_node = (exact_solution - u_reconstructed[element, index])**2

                """
                self.mesh.elevated_w[index] gives the weight at each node. only the index matters
                since the weight distribution is the same for all elements due to GLL
                ----
                self.mesh.elevated_J[element, index] gives the Jacobian at each node.
                The Jacobian is different for each element since the elements can have different sizes.
                """
                WxJxSquared_error_at_nodes.append(squared_error_at_node*self.mesh.elevated_w[index] 
                                                  * self.mesh.elevated_J[element, index])

            error_over_element = np.sum(WxJxSquared_error_at_nodes)
            unsquarerooted_error_per_element.append(error_over_element)

        L2_norm = np.sqrt(np.sum(unsquarerooted_error_per_element))
        return L2_norm
        
    
    def computeH10norm(self, dudx_exact_func):
        """
        Compute the H10 norm of the error between the exact solution and the numerical solution.
        """
        u = self.assemble_global_system_and_solve()

        # mesh elevation for error computation
        psi, dpsi = self.mesh.elevated_evaluation();
        
        # Reconstructed solution at the elevated integration points, shape (N, elevated_p+1)
        dudx_reconstructed = (dpsi @ u).reshape((self.mesh.N, self.mesh.elevated_p+1));

        #task 3
        unsquarerooted_error_per_element = []
        for element in np.arange(self.mesh.N):
            """
            we look at the exact solution at the elevated x coordinates
            elevated coordinates are basically more points (p+3) in the element to get a more accurate error estimate
            compared to the original GLL points which are only p+1 points per element
            """

            nodes_in_element = self.mesh.elevated_x[element] #coordinates of elevated nodes
            WxJxSquared_error_at_nodes = []

            for index, node in enumerate(nodes_in_element):
                # node = the coordinate, index = (0, 1, 2, ...)
            
                exact_solution = dudx_exact_func(node)
                # dudx_reconstructed[element, index] gives the numerical derivative at the elevated node
                squared_error_at_node = (exact_solution - dudx_reconstructed[element, index])**2

                """
                self.mesh.elevated_w[index] gives the weight at each node. only the index matters
                since the weight distribution is the same for all elements due to GLL
                ----
                self.mesh.elevated_J[element, index] gives the Jacobian at each node.
                The Jacobian is different for each element since the elements can have different sizes.
                """
                WxJxSquared_error_at_nodes.append(squared_error_at_node*self.mesh.elevated_w[index] 
                                                  * self.mesh.elevated_J[element, index])

            error_over_element = np.sum(WxJxSquared_error_at_nodes)
            unsquarerooted_error_per_element.append(error_over_element)


        H10_norm = np.sqrt(np.sum(unsquarerooted_error_per_element))
        return H10_norm