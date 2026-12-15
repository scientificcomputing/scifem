# # Real function spaces
#
# Author: Jørgen S. Dokken
#
# License: MIT
#
# This example shows how to use a "real" function space to solve the pure Neumann
# Poisson problem.
# With only Neumann data, the solution is unique only up to an additive constant,
# because adding a constant to $u$ changes neither $\Delta u$ nor $\partial u / \partial n$.
# We fix that constant by prescribing the integral of $u$ over $\Omega$, and enforce this
# constraint with a Lagrange multiplier that lives in a real function space.
#
# ## Mathematical formulation
# ### The pure Neumann problem
# We seek $u \in H^1(\Omega)$ such that
#
# $$
# \begin{aligned}
# -\Delta u &= f \quad \text{in } \Omega, \\
# \frac{\partial u}{\partial n} &= g \quad \text{on } \partial \Omega, \\
# \int_\Omega u~\mathrm{d}x &= h.
# \end{aligned}
# $$
#
# ### Reformulation as a Lagrange multiplier problem
# We write the constraint as $\ell(u) = h$, where $\ell$ is the linear functional on
# $H^1(\Omega)$ defined by
#
# $$
# \begin{aligned}
#   \ell(u) := \int_\Omega u~\mathrm{d}x.
# \end{aligned}
# $$
#
# With this functional, we consider the constrained minimization problem
#
# $$
# \begin{aligned}
#   \min_{u \in H^1(\Omega)}~J(u) \quad \text{subject to} \quad \ell(u) = h,
# \end{aligned}
# $$
#
# where
#
# $$
# \begin{aligned}
#   J(u) := \frac{1}{2}\int_\Omega \nabla u \cdot \nabla u~\mathrm{d}x
#   - \int_\Omega f u~\mathrm{d}x - \int_{\partial \Omega} g u~\mathrm{d}s.
# \end{aligned}
# $$
#
# We enforce the constraint with a Lagrange multiplier $\lambda\in\mathbb{R}$
# and define the Lagrangian
#
# $$
# \begin{aligned}
#   \mathcal{L}(u, \lambda) := J(u) + \lambda \left(\ell(u) - h\right).
# \end{aligned}
# $$
#
# The solution is **not** a minimizer of $\mathcal{L}$: because $\mathcal{L}$ is linear in
# $\lambda$, it is unbounded below whenever the constraint is violated.
# Instead, consider the min/max problem
#
# $$
# \begin{aligned}
#   \min_{u \in H^1(\Omega)}~\max_{\lambda \in \mathbb{R}}~\mathcal{L}(u, \lambda).
# \end{aligned}
# $$ (real-space-min-max)
#
# For a fixed $u$, the inner maximum is
#
# $$
# \begin{aligned}
#   \max_{\lambda \in \mathbb{R}}~\mathcal{L}(u, \lambda) =
#   \begin{cases}
#     J(u) & \text{if } \ell(u) = h,\\
#     +\infty & \text{otherwise},
#   \end{cases}
# \end{aligned}
# $$ (real-space-inner-max)
#
# so minimizing {eq}`real-space-inner-max` over $u$ recovers the constrained minimization problem.
#
# ### Saddle point conditions
# The solution $u^*$ of the min/max problem {eq}`real-space-min-max`, together with a suitable
# multiplier $\lambda^*$, forms a saddle point of $\mathcal{L}$.
#
# ```{admonition} Definition: Saddle point
# A point $(u^*, \lambda^*)$ is a saddle point of $\mathcal{L}$ if
#
# $$
# \begin{aligned}
#   \mathcal{L}(u^*, \lambda) \leq \mathcal{L}(u^*, \lambda^*) \leq \mathcal{L}(u, \lambda^*)
#   \qquad \forall~u \in H^1(\Omega),~\lambda \in \mathbb{R},
# \end{aligned}
# $$ (real-space-saddle-point)
#
# that is, $u^*$ minimizes $\mathcal{L}(\cdot, \lambda^*)$ and $\lambda^*$ maximizes
# $\mathcal{L}(u^*, \cdot)$.
# ```
#
# Because both are extrema, the first variations of $\mathcal{L}$ vanish at a saddle point
# $(u^*, \lambda^*)$:
#
# $$
# \begin{aligned}
# \frac{\partial \mathcal{L}}{\partial u}[\delta u] &= \int_\Omega \nabla u^* \cdot \nabla \delta u~\mathrm{d}x + \lambda^* \ell(\delta u) - \int_\Omega f \delta u~\mathrm{d}x - \int_{\partial \Omega} g \delta u~\mathrm{d}s = 0 && \forall~\delta u \in H^1(\Omega), \\
# \frac{\partial \mathcal{L}}{\partial \lambda}[\delta \lambda] &=\delta \lambda \left(\ell(u^*) - h\right)= 0 && \forall~\delta\lambda\in\mathbb{R}.
# \end{aligned}
# $$ (real-space-stationarity)
#
# The first condition reads $J'(u^*)[\delta u] = -\lambda^* \ell(\delta u)$:
# the derivative of $J$ is a multiple of the derivative of the constraint, with $-\lambda^*$ as
# the coefficient. In particular, $J'(u^*)[\delta u] = 0$ for every variation that preserves the
# constraint, that is, for every $\delta u$ with $\ell(\delta u) = 0$.
# The second condition is the constraint itself.
#
# The constant variation $\delta u = 1$ does not preserve the constraint, because
# $\ell(1) = \vert\Omega\vert \neq 0$, and testing the first condition with it shows what the
# multiplier means. Because $\nabla \delta u = 0$, we obtain
#
# $$
# \begin{aligned}
#   \lambda^* = \frac{1}{\vert\Omega\vert}\left(\int_\Omega f~\mathrm{d}x
#   + \int_{\partial\Omega} g~\mathrm{d}s\right).
# \end{aligned}
# $$ (real-space-multiplier)
#
# Together, the two cases cover all variations, because every $\delta u \in H^1(\Omega)$
# splits into a part that preserves the constraint and a constant:
# $\delta u = \left(\delta u - \ell(\delta u)/\vert\Omega\vert\right) + \ell(\delta u)/\vert\Omega\vert$.
# The first condition is therefore equivalent to $J'(u^*)$ vanishing on all variations that
# preserve the constraint, together with {eq}`real-space-multiplier` for $\lambda^*$.
#
# By the divergence theorem, the original problem has a solution only if the data satisfy the
# compatibility condition $\int_\Omega f~\mathrm{d}x + \int_{\partial\Omega} g~\mathrm{d}s = 0$.
# The multiplier therefore measures how far the data are from being compatible:
# $\lambda^* = 0$ for compatible data, and otherwise $u^*$ solves $-\Delta u^* = f - \lambda^*$,
# where subtracting the constant $\lambda^*$ restores compatibility.
# We use {eq}`real-space-multiplier` to verify the computed multiplier in
# {ref}`real-space-post-processing`.
#
# ```{admonition} Stationary points are saddle points
# :class: note
# Conversely, any $(u^*, \lambda^*)$ satisfying the stationarity conditions
# {eq}`real-space-stationarity` is a saddle point,
# because $\mathcal{L}$ is convex in $u$ and linear (hence concave) in $\lambda$:
# - $\mathcal{L}(\cdot, \lambda^*)$ is a convex quadratic functional, so a vanishing first
#   variation means that $u^*$ is its global minimizer. This gives the right inequality
#   in {eq}`real-space-saddle-point`.
# - The second condition gives $\ell(u^*) = h$, so $\mathcal{L}(u^*, \lambda) = J(u^*)$
#   for every $\lambda$. The left inequality in {eq}`real-space-saddle-point` therefore
#   holds with equality.
# ```
#
# ### Weak formulation
# With the stars dropped from the saddle point conditions, we obtain the weak formulation:
# find $(u, \lambda) \in H^1(\Omega)\times\mathbb{R}$ such that
#
# $$
# \begin{aligned}
# \int_\Omega \nabla u \cdot \nabla \delta u~\mathrm{d}x + \lambda \int_\Omega \delta u~\mathrm{d}x &= \int_\Omega f \delta u~\mathrm{d}x + \int_{\partial \Omega} g \delta u~\mathrm{d}s && \forall~\delta u \in H^1(\Omega),\\
# \delta \lambda \int_\Omega u~\mathrm{d}x &= \delta \lambda h && \forall~\delta\lambda\in\mathbb{R}.
# \end{aligned}
# $$
#
# Here $\lambda$ and $\delta\lambda$ are real numbers, not functions on $\Omega$.
# In the implementation below, they are represented by functions in the real function space,
# that is, a space of functions that take the same value everywhere in $\Omega$.
# Because of that, UFL lets us write the terms as integrands; for example,
# `ufl.inner(u, dl) * ufl.dx` equals $\delta\lambda\int_\Omega u~\mathrm{d}x$.

# ## Implementation
# We start by importing the necessary modules.
# ```{admonition} Clickable functions and classes
# For the modules imported in this example, you can click on the name of a function or class
# to go to its documentation page.
# ```

# +
from packaging.version import Version
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx.fem.petsc

import numpy as np
from scifem import create_real_functionspace, assemble_scalar
from scifem.petsc import apply_lifting_and_set_bc
import ufl
import pyvista
# -

# Next, we create the domain with {py:mod}`dolfinx`: the unit square, divided into
# $N \times N$ squares, each split into two triangles.
# On this mesh, we use first-order Lagrange elements for $u$.
# We derive the data $f$, $g$, and $h$ with {py:mod}`ufl` from the manufactured solution
#
# $$
# \begin{aligned}
#   u_{\mathrm{exact}}(x, y) := 0.3y^2 + \sin(2\pi x).
# \end{aligned}
# $$

# +
N = 20
mesh = dolfinx.mesh.create_unit_square(
    MPI.COMM_WORLD, N, N, dolfinx.mesh.CellType.triangle, dtype=np.float64
)
V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))


def u_exact(x):
    return 0.3 * x[1] ** 2 + ufl.sin(2 * ufl.pi * x[0])


x = ufl.SpatialCoordinate(mesh)
n = ufl.FacetNormal(mesh)
g = ufl.dot(ufl.grad(u_exact(x)), n)
f = -ufl.div(ufl.grad(u_exact(x)))
h = assemble_scalar(u_exact(x) * ufl.dx)

# -

# ### Creating the real function space and the mixed function space
# For the Lagrange multiplier, we create the real function space with
# {py:func}`scifem.create_real_functionspace`.
# The result is a {py:class}`dolfinx.fem.FunctionSpace` with a single degree of freedom,
# which represents a constant over the whole domain.
#
# `````{note}
# {py:func}`scifem.create_real_functionspace` is deprecated on DOLFINx >=v0.11.0 in favor of
# {py:func}`basix.ufl.real_element`, which is now the recommended way to build this space.
# This example keeps {py:func}`create_real_functionspace<scifem.create_real_functionspace>`
# for consistency with older DOLFINx versions that do not have the basix real element.
#
# The only thing that changes is how `R` is created. Instead of the line below,
# on DOLFINx >=v0.11.0 one would write
# ````python
# element = basix.ufl.real_element(mesh.basix_cell(), dtype=mesh.geometry.x.dtype)
# R = dolfinx.fem.functionspace(mesh, element)
# ````
# `````

R = create_real_functionspace(mesh)

# Next, we combine $V$ and $R$ into a mixed function space.
#
# ```{admonition} Note on DOLFINx versions
# The API for block problems in DOLFINx has changed considerably over the last few versions.
# We recommend DOLFINx v0.9.0 or later, where {py:class}`ufl.MixedFunctionSpace` combines any
# number of function spaces into a mixed function space.
# As with a {py:func}`basix.ufl.mixed_element`, one can then call {py:func}`ufl.TrialFunctions`
# and {py:func}`ufl.TestFunctions` on it.
# ```

if Version(dolfinx.__version__) == Version("0.8.0"):
    u = ufl.TrialFunction(V)
    lmbda = ufl.TrialFunction(R)
    du = ufl.TestFunction(V)
    dl = ufl.TestFunction(R)
elif Version(dolfinx.__version__) >= Version("0.9.0.0"):
    W = ufl.MixedFunctionSpace(V, R)
    u, lmbda = ufl.TrialFunctions(W)
    du, dl = ufl.TestFunctions(W)
else:
    raise RuntimeError("Unsupported version of dolfinx")

# ### Defining and assembling the variational problem
# We now define the weak formulation as a block form.

# +
zero = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0))

a00 = ufl.inner(ufl.grad(u), ufl.grad(du)) * ufl.dx
a01 = ufl.inner(lmbda, du) * ufl.dx
a10 = ufl.inner(u, dl) * ufl.dx
L0 = ufl.inner(f, du) * ufl.dx + ufl.inner(g, du) * ufl.ds
L1 = ufl.inner(zero, dl) * ufl.dx

a = [[a00, a01], [a10, None]]
L = [L0, L1]
a_compiled = dolfinx.fem.form(a)
L_compiled = dolfinx.fem.form(L)
# -

# The block form `a` mirrors the weak formulation: `a00` and `a01` come from the first
# equation, `a10` from the second, and `None` marks the zero block, because $\lambda$ does not
# appear in the second equation.
# Because `a01` and `a10` are transposes of each other, the assembled matrix is symmetric,
# and because of the zero block, it is indefinite.
# It has positive eigenvalues associated with the minimization in $u$ and a negative
# eigenvalue associated with the maximization in $\lambda$.
# This sign pattern is the discrete counterpart of the saddle point.
#
# The constraint value $h$ is not part of the block form.
# We insert it once the right-hand side vector is assembled.
# We assemble the matrix and vector with {py:func}`dolfinx.fem.petsc.assemble_matrix`
# and {py:func}`dolfinx.fem.petsc.assemble_vector`.

if Version(dolfinx.__version__) < Version("0.10.0"):
    A = dolfinx.fem.petsc.assemble_matrix_block(a_compiled)
else:
    A = dolfinx.fem.petsc.assemble_matrix(a_compiled)
A.assemble()


# In DOLFINx v0.10.0 and later, {py:func}`dolfinx.fem.petsc.assemble_vector` treats block forms
# the same way as standard and `nest` assembly.
# As a result, lifting must be applied manually.
# Because this problem has no Dirichlet boundary conditions, we could skip the lifting step,
# but we include it for clarity.

# +
bcs = []


if Version(dolfinx.__version__) < Version("0.10.0"):
    b = dolfinx.fem.petsc.assemble_vector_block(L_compiled, a_compiled, bcs=bcs)
else:
    b = dolfinx.fem.petsc.assemble_vector(L_compiled, kind="mpi")
    apply_lifting_and_set_bc(b, a_compiled, bcs=bcs)
# -

# Next, we modify the second block of the right-hand side vector to contain the constraint
# value $h$.
# In newer versions of DOLFINx (v0.10.0 and later), this is done with
# {py:func}`dolfinx.fem.petsc.assign`.
# Older versions need direct access to the local sub-vectors.

# +
uh = dolfinx.fem.Function(V, name="u")

if Version(dolfinx.__version__) >= Version("0.10.0"):
    # Store h in a function in the real function space
    rh = dolfinx.fem.Function(R)
    rh.x.array[0] = h
    # Set the primal part to zero, so that only h is added to the right-hand side vector
    b_real_space = b.duplicate()
    uh.x.array[:] = 0
    # Copy both parts into `b_real_space`
    dolfinx.fem.petsc.assign([uh, rh], b_real_space)
    # Add the values to the right-hand side vector
    b.axpy(1, b_real_space)
    # Destroy the temporary work vector
    b_real_space.destroy()
else:
    from dolfinx.cpp.la.petsc import scatter_local_vectors, get_local_vectors
    if Version(dolfinx.__version__) < Version("0.9.0"):
        maps = [(V.dofmap.index_map, V.dofmap.index_map_bs), (R.dofmap.index_map, R.dofmap.index_map_bs)]
    else:
        maps = [(Wi.dofmap.index_map, Wi.dofmap.index_map_bs) for Wi in W.ufl_sub_spaces()]

    b_local = get_local_vectors(b, maps)
    b_local[1][:] = h
    scatter_local_vectors(
            b,
            b_local,
            maps,
        )
    b.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
# -

# ### Solving the linear system
# We solve the linear system with {py:mod}`petsc4py`.
# Because the block matrix is indefinite, the conjugate gradient method does not apply,
# and we use a direct solver (LU factorization with MUMPS).

# +
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
ksp.setType("preonly")
pc = ksp.getPC()
pc.setType("lu")
pc.setFactorSolverType("mumps")

if Version(dolfinx.__version__) >= Version("0.10.0"):
    xh = b.duplicate()
else:
    xh = dolfinx.fem.petsc.create_vector_block(L_compiled)

ksp.solve(b, xh)
xh.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
# -

# We extract the solution $u_h$ and the multiplier $\lambda_h$ from the block system.

uh = dolfinx.fem.Function(V, name="u")
if Version(dolfinx.__version__) >= Version("0.10.0"):
    dolfinx.fem.petsc.assign(xh, [uh, rh])
else:
    rh = dolfinx.fem.Function(R)
    x_local = get_local_vectors(xh, maps)
    uh.x.array[: len(x_local[0])] = x_local[0]
    uh.x.scatter_forward()
    rh.x.array[: len(x_local[1])] = x_local[1]
rh.x.scatter_forward()

# We destroy the PETSc objects, which are no longer needed.

b.destroy()
xh.destroy()
A.destroy()
ksp.destroy()

# (real-space-post-processing)=
# ### Post-processing
# To check the solution, we compute the $L^2(\Omega)$ error between $u_h$ and the exact
# solution with the convenience function {py:func}`scifem.assemble_scalar`.


diff = uh - u_exact(x)
error = ufl.inner(diff, diff) * ufl.dx
print(f"L2 error: {np.sqrt(assemble_scalar(error)):.2e}")

# For first-order Lagrange elements, the $L^2(\Omega)$ error decreases quadratically with the
# mesh size, so doubling $N$ should reduce the printed error by a factor of about four.
#
# We also verify the multiplier against {eq}`real-space-multiplier`.
# Because the constant function $1$ is in the discrete space $V_h$, testing with $\delta u = 1$
# is also valid in the discrete problem.
# Hence, $\lambda_h$ satisfies {eq}`real-space-multiplier` up to round-off and quadrature error,
# independently of the mesh resolution.
# Our data come from a manufactured solution and are therefore compatible: both values are
# zero up to round-off, and so is their difference.

# +
lambda_h = rh.x.array[0]
volume = assemble_scalar(dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0)) * ufl.dx)
lambda_expected = assemble_scalar(f * ufl.dx + g * ufl.ds) / volume
print(f"Multiplier: computed {lambda_h:.2e}, expected {lambda_expected:.2e}")
print(f"Multiplier difference: {abs(lambda_h - lambda_expected):.2e}")
# -

# Finally, we plot $u_h$ as a height field over the mesh.
# The wireframe shows the flat mesh, and the surface shows the mesh displaced by $u_h$.

# +
vtk_mesh = dolfinx.plot.vtk_mesh(V)

grid = pyvista.UnstructuredGrid(*vtk_mesh)
grid.point_data["u"] = uh.x.array.real

warped = grid.warp_by_scalar("u", factor=1)
plotter = pyvista.Plotter()
plotter.add_mesh(grid, style="wireframe")
plotter.add_mesh(warped)
plotter.export_vtksz("real_function_space.vtksz")
plotter.show(screenshot="real_function_space.png")
# -
