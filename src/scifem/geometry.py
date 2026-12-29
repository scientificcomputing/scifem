import dolfinx
import numpy as np
import numpy.typing as npt
import warnings
from scifem._scifem import closest_point_projection_float64, closest_point_projection_float32
import fenicsx_compat


def project_onto_simplex(
    v: npt.NDArray[np.float64 | np.float32],
) -> npt.NDArray[np.float64 | np.float32]:
    """
    Exact projection of vector v onto the simplex {x >= 0, sum(x) <= 1}.

    See Algorithm 1: Laurent Condat. Fast Projection onto the Simplex and the l1 Ball.
    Mathematical Programming, Series A, 2016, 158 (1), pp.575-585.
    ⟨DOI: 10.1007/s10107-015-0946-6⟩.


    Args:
        v: The vector to project onto simplex

    Return:
        The projection of v onto the simplex.

    """
    # 1. First try the unconstrained positive quadrant projection
    v = v.reshape(-1)
    u = np.maximum(v, 0.0)
    if np.sum(u) <= 1.0:
        return u

    # 2. Otherwise, project exactly onto the slanted face sum(x) = 1
    tdim = len(v)
    sort_v = np.sort(v)[::-1]
    cssv = np.cumsum(sort_v)

    # Find the primal-dual root
    # sum x_i = a
    # Find K: = max (k in [1,.. N] such that sum_{r=1}^k sort_v[r] - a)/k < u_k
    # Multiply by k and take the last true entry to get the index rho
    K = np.nonzero(sort_v * np.arange(1, tdim + 1) > (cssv - 1.0))[0][-1]
    tau = (cssv[K] - 1.0) / (K + 1.0)

    return np.maximum(v - tau, 0.0)


def closest_point_projection(
    mesh: dolfinx.mesh.Mesh,
    cells: npt.NDArray[np.int32],
    target_points: npt.NDArray[np.float64 | np.float32],
    tol_x: float | None = None,
    tol_dist: float = 1e-10,
    tol_grad: float = 1e-10,
    max_iter: int = 2000,
    max_ls_iter: int = 250,
    num_threads: int = 1,
):
    """Projects a 3D point onto a cell in a potentially higher order mesh.

    Uses the Goldstein-Levitin-Polyak Gradient projection method, where
    potential simplex constraints are handled by an exact projection using a
    primal-dual root finding method. See:
    - Held, M., Wolfe, P., Crowder, H.: Validation of subgradient optimization (1974)
    - Laurent Condat. Fast Projection onto the Simplex and the l1 Ball. (2016)
    - Dimitri P. Bertsekas, "On the Goldstein-Levitin-Polyak gradient projection method," (1976)

    Args:
        mesh: The mesh containing the cells.
        cells: The local indices of the cells to project onto.
        target_points: (n, 3) numpy array, the 3D points to project.
        tol_x: Tolerance for changes between iterates in the reference coordinates.
            If None, uses the square root of machine precision.
        tol_grad: Tolerance for determination based on the gradient norm.
            The gradient is compared with the squared Frobenius norm of the Jacobian,
            such that the tolerance is relative to the cell size.
        tol_dist: Tolerance used to determine if the projected point is close enough to
            the target point to stop optimization. This is an absolute distance, in the
            length unit of the mesh.
        max_iter: int, the maximum number of iterations for the projected gradient method.
        max_ls_iter: int, the maximum number of line search iterations.
        num_threads: int, the number of threads to use for parallel projection.

    Returns:
        A tuple of arrays containing the closest points (in physical space)
        and reference coordinates for each cell to each target point.
    """
    xdtype = mesh.geometry.x.dtype
    if tol_x is None:
        tol_x = float(np.sqrt(np.finfo(xdtype).eps))
    if xdtype == np.float64:
        return closest_point_projection_float64(
            mesh._cpp_object,
            cells,
            target_points,
            tol_x=tol_x,
            tol_dist=tol_dist,
            tol_grad=tol_grad,
            max_iter=max_iter,
            max_ls_iter=max_ls_iter,
            num_threads=num_threads,
        )
    elif xdtype == np.float32:
        return closest_point_projection_float32(
            mesh._cpp_object,
            cells,
            target_points,
            tol_x=tol_x,
            tol_dist=tol_dist,
            tol_grad=tol_grad,
            max_iter=max_iter,
            max_ls_iter=max_ls_iter,
            num_threads=num_threads,
        )
    else:
        raise TypeError(f"Unsupported mesh coordinate dtype {xdtype}.")


def _closest_point_projection(
    mesh: dolfinx.mesh.Mesh,
    cells: npt.NDArray[np.int32],
    target_points: npt.NDArray[np.float64 | np.float32],
    tol_x: float | None = None,
    tol_dist: float = 1e-10,
    tol_grad: float = 1e-10,
    max_iter: int = 2000,
    max_ls_iter: int = 250,
) -> tuple[npt.NDArray[np.float64 | np.float32], npt.NDArray[np.float64 | np.float32]]:
    """Projects a 3D point onto a cell in a potentially higher order mesh.

    NOTE:
        Reference implementation in Python. This should only be used for testing and debugging,
        and is not optimized for performance. The performant implementation can be found in
        :py:func:`closest_point_projection`.

    Uses the Goldstein-Levitin-Polyak Gradient projection method, where
    potential simplex constraints are handled by an exact projection using a
    primal-dual root finding method. See:
    - Held, M., Wolfe, P., Crowder, H.: Validation of subgradient optimization (1974)
    - Laurent Condat. Fast Projection onto the Simplex and the l1 Ball. (2016)
    - Dimitri P. Bertsekas, "On the Goldstein-Levitin-Polyak gradient projection method," (1976)

    Args:
        mesh: The mesh containing the cell.
        cells: The local indices of the cells to project onto.
        target_points: (n, gdim) numpy array, the points to project.
        tol_x: Tolerance for changes between iterates in the reference coordinates.
            If None, uses the square root of machine precision.
        tol_grad: Tolerance for determination based on the gradient norm.
            The gradient is compared with the squared Frobenius norm of the Jacobian,
            such that the tolerance is relative to the cell size.
        tol_dist: Tolerance used to determine if the projected point is close enough to
            the target point to stop optimization. This is an absolute distance, in the
            length unit of the mesh.
        max_iter: int, the maximum number of iterations for the projected gradient method.
        max_ls_iter: int, the maximum number of line search iterations.

    Returns:
        A tuple of arrays containing the closest points (in physical space)
        and reference coordinates for each cell to each target point.
    """
    dtype = mesh.geometry.x.dtype
    tol_x = float(np.sqrt(np.finfo(dtype).eps)) if tol_x is None else tol_x

    # Extract scalar element of mesh
    ufl_domain = mesh.ufl_domain()
    assert ufl_domain is not None
    element = ufl_domain.ufl_coordinate_element().sub_elements[0]
    tdim = mesh.topology.dim
    # Get the coordinates of the nodes for the specified cell
    sub_xdofs = fenicsx_compat.dofmap(mesh)[cells]
    # Output form is (num_cells, num_xnodes_per_cell, gdim)
    node_coords = mesh.geometry.x[sub_xdofs][:, :, : mesh.geometry.dim]
    target_points = target_points.reshape(-1, mesh.geometry.dim)

    # Constraints and Bounds
    cell_type = mesh.topology.cell_type

    # Set initial guess and tolerance for solver
    if cell_type in (
        dolfinx.mesh.CellType.triangle,
        dolfinx.mesh.CellType.tetrahedron,
        dolfinx.mesh.CellType.interval,
    ):
        plus_val = 1
    else:
        plus_val = 0
    initial_guess = np.full(mesh.topology.dim, 1 / (mesh.topology.dim + plus_val), dtype=dtype)
    closest_points = np.zeros((target_points.shape[0], mesh.geometry.dim), dtype=dtype)
    reference_points = np.zeros((target_points.shape[0], mesh.topology.dim), dtype=dtype)
    is_simplex = cell_type in [
        dolfinx.mesh.CellType.triangle,
        dolfinx.mesh.CellType.tetrahedron,
    ]

    if is_simplex:

        def project(x):
            return project_onto_simplex(x)
    else:

        def project(x):
            return np.clip(x, 0.0, 1.0)

    for i, (coord, target_point) in enumerate(zip(node_coords, target_points)):
        target_point = target_point[: mesh.geometry.dim]
        coord = coord.reshape(-1, mesh.geometry.dim)
        x_k = initial_guess.copy()
        alpha = 0.0

        for k in range(max_iter):
            x_old = x_k.copy()

            # Evaluate basis functions and first order derivatives at current reference point
            tab = element.tabulate(1, x_k.reshape(1, tdim))

            # Push forward to physical space
            surface_point = np.dot(tab[0, 0, :], coord)

            diff = surface_point - target_point
            # Compute the gradient in reference coordinates using the Jacobian (tangent vectors)
            tangents = np.dot(tab[1 : tdim + 1, 0, :], coord)
            g = np.dot(tangents, diff)

            # Check for convergence in gradient norm. Both the gradient and the squared
            # Jacobian norm scale with the square of the cell size, which makes the check
            # independent of the length unit of the mesh.
            # The check includes equality, as both are zero if the Jacobian is.
            jac_norm_sq = np.sum(tangents**2)
            if np.linalg.norm(g) <= tol_grad * jac_norm_sq:
                break

            # 3. Goldstein-Polyak-Levitin Projected Line Search
            # Bertsekas (1976) Eq. (14) - Armijo Rule along the Projection Arc
            sigma = 0.1  # Sufficient decrease parameter (0 < sigma < 0.5)
            beta = 0.5  # Reduction factor (0 < beta < 1)
            # The first step is 1 / |J|_F^2, as the gradient scales with the square of the cell
            # size. It is at most 1 / lambda_max(J^T J), and thus short enough on an affine cell.
            # Later steps start from twice the last accepted one, to use longer steps wherever
            # the cell admits them.
            alpha = 1 / jac_norm_sq if k == 0 else 2 * alpha

            target_reached = False
            for li in range(max_ls_iter):
                # Apply the exact analytical simplex projection
                x_new = project(x_k - alpha * g)

                # The actual physical step we took after hitting the geometric walls
                actual_step = x_new - x_k

                # Evaluate distance at the projected point
                tab_new = element.tabulate(0, x_new.reshape(1, tdim))
                S_new = np.dot(tab_new[0, 0, :], coord)
                diff_new = S_new - target_point
                new_dist_sq = 0.5 * np.dot(diff_new, diff_new)
                if new_dist_sq < 0.5 * tol_dist**2:
                    # We are close enough to the target point, no need for further line search
                    target_reached = True
                    break

                # Bertsekas Eq. (14) condition:
                # f(x_new) <= f(x_k) + sigma * grad_f(x_k)^T * (x_new - x_k)
                # Note: g is grad_f(x_k)
                # The change f(x_new) - f(x_k) is computed from the displacement of the surface
                # point, as the difference between the two squared distances is lost in round-off
                # when it is small compared to the distances themselves.
                change = 0.5 * np.dot(S_new - surface_point, diff_new + diff)
                if change <= sigma * np.dot(g, actual_step):
                    # Condition satisfied
                    break

                # A step shorter than tol_x is always accepted, as it ends the iterations below
                if np.linalg.norm(actual_step) < tol_x:
                    break

                # Reduction step (Backtracking)
                alpha *= beta

            if li == max_ls_iter - 1:
                warnings.warn(
                    f"Line search failed to converge after {max_ls_iter} iterations "
                    + f"for cell {cells[i]}  and {target_point=}."
                )
            x_k[:] = x_new

            if target_reached:
                break

            # 4. Check for convergence
            if np.linalg.norm(x_k - x_old) < tol_x:
                break

        assert np.allclose(project(x_k), x_k), "Projection failed to satisfy constraints"

        # Final coordinate extraction
        tab_final = element.tabulate(0, x_k.reshape(1, tdim))
        closest_points[i] = np.dot(tab_final[0, 0, :], coord)
        reference_points[i] = x_k

        if k == max_iter - 1:
            raise RuntimeError(
                f"Projected gradient method failed to converge after {max_iter} iterations ",
                f"for cell {cells[i]} and {target_point=} and final iterate {x_k=} ",
                f"and final point {closest_points[i]} with final distance ",
                f"{np.linalg.norm(closest_points[i] - target_point)}.",
            )
    return closest_points, reference_points
