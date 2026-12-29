from mpi4py import MPI
import dolfinx
import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
import fenicsx_compat
from scifem import closest_point_projection
from scifem.geometry import project_onto_simplex, _closest_point_projection
import ufl
import basix.ufl
import pytest


def scipy_project_point_to_element(
    mesh: dolfinx.mesh.Mesh,
    cells: npt.NDArray[np.int64],
    target_points: npt.NDArray[np.float64 | np.float32],
    method=None,
    tol: float | None = None,
):
    """
    Projects a 3D point onto a cell in a potentially higher order mesh.

    Args:
        mesh: {py:class}`dolfinx.mesh.Mesh`, the mesh containing the cell.
        cells: {py:class}`numpy.ndarray`, the indices of the cells to project onto.
        target_point: (N,gdim) numpy array, the 3D point to project.
        method: str, the optimization method to use.
        tol: float, the tolerance for the optimizer.

    Returns:
        dict: A dictionary containing the reference coordinates, closest 3D point, and distance.
    """

    # Extract scalar element of mesh
    ufl_domain = mesh.ufl_domain()
    assert ufl_domain is not None
    element = ufl_domain.ufl_coordinate_element().sub_elements[0]

    # Get the coordinates of the nodes for the specified cell
    node_coords = mesh.geometry.x[fenicsx_compat.dofmap(mesh)[cells]][:, :, : mesh.geometry.dim]
    target_points = target_points.reshape(-1, mesh.geometry.dim)
    # cmap = mesh.geometry.cmap

    # Constraints and Bounds
    cell_type = mesh.topology.cell_type
    if cell_type in (dolfinx.mesh.CellType.triangle, dolfinx.mesh.CellType.tetrahedron):
        method = method or "SLSQP"
        constraint = {"type": "ineq", "fun": lambda x: 1.0 - np.sum(x)}
        d = 1.0
    elif cell_type == dolfinx.mesh.CellType.interval:
        method = method or "L-BFGS-B"
        constraint = {}
        d = 1.0
    else:
        method = method or "L-BFGS-B"
        constraint = {}
        d = 0.0
    bounds = [(0.0, 1.0) for _ in range(mesh.topology.dim)]

    # Set initial guess and tolerance for solver

    initial_guess = np.full(mesh.topology.dim, 1 / (mesh.topology.dim + d), dtype=np.float64)
    tol = np.sqrt(np.finfo(mesh.geometry.x.dtype).eps) if tol is None else tol
    closest_points = np.zeros(
        (target_points.shape[0], mesh.geometry.dim), dtype=mesh.geometry.x.dtype
    )
    ref_points = np.zeros((target_points.shape[0], mesh.topology.dim), dtype=mesh.geometry.x.dtype)
    for i, (coord, target_point) in enumerate(zip(node_coords, target_points)):
        coord = coord.reshape(-1, mesh.geometry.dim)

        def S(x_ref):
            N_vals = element.tabulate(0, x_ref.reshape(1, mesh.topology.dim))[0, 0, :]
            return np.dot(N_vals, coord)

        def dSdx_ref(x_ref):
            """Evaluate jacobian (tangent vectors) at the given reference coordinates."""
            dN = element.tabulate(1, x_ref.reshape(1, mesh.topology.dim))[
                1 : mesh.topology.dim + 1, 0, :
            ]
            return np.dot(dN, coord)

        def objective(x_ref):
            surface_point = S(x_ref)
            diff = surface_point - target_point
            return 0.5 * np.dot(diff, diff)

        def objective_grad(x_ref):
            diff = S(x_ref) - target_point
            tangents = dSdx_ref(x_ref)
            return np.dot(tangents, diff)

        opts = {"ftol": tol, "maxiter": 250, "gtol": 1e3 * tol}
        if method != "L-BFGS-B":
            opts["disp"] = False  # Deprecated option L-BFGS-B
        res = minimize(
            objective,
            initial_guess,
            method=method,
            jac=objective_grad,
            bounds=bounds,
            constraints=constraint,
            tol=tol,
            options=opts,
        )
        closest_points[i] = S(res.x)
        ref_points[i] = res.x
        assert res.success, f"Optimization failed for {cells[i]} and {target_point=}: {res.message}"
    return closest_points, ref_points


@pytest.mark.parametrize("num_threads", [1, 2, 4])
@pytest.mark.parametrize("order", [1, 2])
def test_2D_manifold(order, num_threads):
    comm = MPI.COMM_SELF

    # Curved quadratic triangle in 3D (6 nodes)
    curved_nodes = np.array(
        [
            [0.0, 0.0, 0.0],  # Node 0: Vertex
            [1.0, 0.0, 0.0],  # Node 1: Vertex
            [0.0, 1.0, 0.0],  # Node 2: Vertex
            [0.6, 0.6, 0.0],  # Node 4: Edge 1-2
            [0.1, 0.5, 0.2],  # Node 5: Edge 2-0 (curved upward in Z)
            [0.5, 0.1, 0.2],  # Node 3: Edge 0-1 (curved upward in Z)
        ]
    )
    cells = np.array([[0, 1, 2, 3, 4, 5]], dtype=np.int64)  # Single curved triangle element
    c_el = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", order, shape=(3,)))
    if order == 1:
        curved_nodes = curved_nodes[:3]  # Use only vertices for linear case
        cells = cells[:, :3]
    mesh = dolfinx.mesh.create_mesh(comm, cells=cells, x=curved_nodes, e=c_el)

    tol_x = 5e-6
    tol_dist = 1e-7
    theta = np.linspace(0, 4 * np.pi, 3_016)
    rand = np.random.RandomState(42)
    R = rand.rand(len(theta))
    z = rand.rand(len(theta)) * 0.5  # Add some random z variation
    points = np.vstack([R * np.cos(theta), R * np.sin(theta), z]).T

    cells = np.zeros(points.shape[0], dtype=np.int32)

    closest_point, closest_ref = closest_point_projection(
        mesh,
        cells,
        points,
        tol_x=tol_x,
        tol_dist=tol_dist,
        tol_grad=1e-16,
        max_iter=500,
        max_ls_iter=50,
        num_threads=num_threads,
    )

    (result_scipy, _ref_scipy) = scipy_project_point_to_element(mesh, cells, points, tol=tol_x**2)

    result, ref_coords = _closest_point_projection(
        mesh, cells, points, tol_x=tol_x, tol_dist=tol_dist
    )

    # Check that python and C++ implementations give the same result
    np.testing.assert_allclose(result, closest_point, atol=tol_dist)
    np.testing.assert_allclose(ref_coords, closest_ref, atol=10 * tol_x)

    # Check that our implementation does not end up further away than scipy, allowing for
    # some tolerance due to different optimization methods. It can end up closer, as there
    # might be several local minima on a curved cell.
    diff_scifem = closest_point - points
    dist_scifem = 0.5 * np.sum(diff_scifem**2, axis=1)
    diff_scipy = result_scipy - points
    dist_scipy = 0.5 * np.sum(diff_scipy**2, axis=1)
    assert np.all(dist_scifem <= dist_scipy * (1 + 1e-6) + 50 * tol_dist)

    for coord in closest_ref:
        # Check that we are within the bounds of the simplex
        ref_proj = project_onto_simplex(coord)
        np.testing.assert_allclose(ref_proj, coord)


@pytest.mark.parametrize("num_threads", [1, 2, 4])
@pytest.mark.parametrize("order", [1, 2])
def test_3D_curved_cell(order, num_threads):
    comm = MPI.COMM_SELF

    curved_nodes_tet = np.array(
        [
            [0.0, 0.0, 0.0],  # 0: Vertex
            [1.0, 0.0, 0.0],  # 1: Vertex
            [0.0, 1.0, 0.0],  # 2: Vertex
            [0.0, 0.0, 1.0],  # 3: Vertex
            [0.0, 0.5, 0.5],  # 4: Edge 2-3
            [0.5, 0.0, 0.5],  # 5: Edge 1-3
            [0.5, 0.5, 0.0],  # 6: Edge 1-2
            [0.0, 0.0, 0.5],  # 9: Edge 0-3
            [0.0, 0.5, 0.2],  # 8: Edge 0-2 (Curved)
            [0.5, 0.0, 0.2],  # 7: Edge 0-1 (Curved)
        ],
        dtype=np.float64,
    )
    cells_tet = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=np.int64)

    domain_tet = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", order, shape=(3,)))
    if order == 1:
        curved_nodes_tet = curved_nodes_tet[:4]  # Use only vertices for linear case
        cells_tet = cells_tet[:, :4]
    mesh = dolfinx.mesh.create_mesh(comm, cells=cells_tet, x=curved_nodes_tet, e=domain_tet)

    rand = np.random.RandomState(32)
    M = 5_001
    points = rand.rand(M, 3) - 0.5 * rand.rand(M, 3)
    tol_x = 1e-7
    tol_dist = 1e-7

    cells = np.zeros(points.shape[0], dtype=np.int32)
    closest_point, closest_ref = closest_point_projection(
        mesh,
        cells,
        points,
        tol_x=tol_x,
        tol_dist=tol_dist,
        tol_grad=1e-16,
        max_iter=500,
        max_ls_iter=50,
        num_threads=num_threads,
    )
    (result_scipy, _ref_scipy) = scipy_project_point_to_element(mesh, cells, points, tol=tol_x**2)
    result, ref_coords = _closest_point_projection(
        mesh,
        cells,
        points,
        tol_x=tol_x,
        tol_dist=tol_dist,
        tol_grad=1e-16,
    )

    # Check that python and C++ implementations give the same result
    np.testing.assert_allclose(result, closest_point, atol=tol_dist)
    np.testing.assert_allclose(ref_coords, closest_ref, atol=10 * tol_x)

    # Check that our implementation does not end up further away than scipy, allowing for
    # some tolerance due to different optimization methods. It can end up closer, as there
    # might be several local minima on a curved cell.
    diff_scifem = closest_point - points
    dist_scifem = 0.5 * np.sum(diff_scifem**2, axis=1)
    diff_scipy = result_scipy - points
    dist_scipy = 0.5 * np.sum(diff_scipy**2, axis=1)
    assert np.all(dist_scifem <= dist_scipy * (1 + 1e-6) + 50 * tol_dist)

    for coord in closest_ref:
        # Check that we are within the bounds of the simplex
        ref_proj = project_onto_simplex(coord)
        np.testing.assert_allclose(ref_proj, coord)


@pytest.mark.parametrize("num_threads", [1, 2, 4])
@pytest.mark.parametrize("order", [1, 2])
def test_1D_manifold(order, num_threads):
    comm = MPI.COMM_SELF

    # Curved quadratic triangle in 2D (5 nodes)
    curved_nodes = np.array(
        [
            [0.0, 0.0],  # Node 0: Vertex
            [1.0, 0.0],  # Node 1: Vertex
            [0.3, 0.5],
        ]
    )
    cells = np.array([[0, 1, 2]], dtype=np.int64)  # Single curved triangle element
    if order == 1:
        curved_nodes = curved_nodes[:2]  # Use only vertices for linear case
        cells = cells[:, :2]

    c_el = ufl.Mesh(basix.ufl.element("Lagrange", "interval", order, shape=(2,)))
    mesh = dolfinx.mesh.create_mesh(comm, cells=cells, x=curved_nodes, e=c_el)

    tol_x = 5e-6
    tol_dist = 2e-6
    theta = np.linspace(0, 4 * np.pi, 3_016)
    rand = np.random.RandomState(42)
    R = rand.rand(len(theta))
    y = rand.rand(len(theta)) * 0.5  # Add some random z variation
    points = np.vstack([R * np.cos(theta), y]).T

    cells = np.zeros(points.shape[0], dtype=np.int32)
    (result_scipy, _ref_scipy) = scipy_project_point_to_element(mesh, cells, points, tol=tol_x**2)

    result, ref_coords = _closest_point_projection(
        mesh, cells, points, tol_x=tol_x, tol_dist=tol_dist, tol_grad=1e-16
    )

    closest_point, closest_ref = closest_point_projection(
        mesh,
        cells,
        points,
        tol_x=tol_x,
        tol_dist=tol_dist,
        tol_grad=1e-16,
        max_iter=500,
        max_ls_iter=50,
        num_threads=num_threads,
    )

    # Check that python and C++ implementations give the same result
    np.testing.assert_allclose(result, closest_point, atol=tol_dist)
    np.testing.assert_allclose(ref_coords, closest_ref, atol=10 * tol_x)

    # Check that our implementation does not end up further away than scipy, allowing for
    # some tolerance due to different optimization methods. It can end up closer, as there
    # might be several local minima on a curved cell.
    diff_scifem = closest_point - points
    dist_scifem = 0.5 * np.sum(diff_scifem**2, axis=1)
    diff_scipy = result_scipy - points
    dist_scipy = 0.5 * np.sum(diff_scipy**2, axis=1)
    assert np.all(dist_scifem <= dist_scipy * (1 + 1e-6) + 50 * tol_dist)

    for coord in closest_ref:
        # Check that we are within the bounds of the simplex
        ref_proj = project_onto_simplex(coord)
        np.testing.assert_allclose(ref_proj, coord)


def create_irregular_cell(
    cell_type: str, order: int, scale: float = 1.0, dtype: npt.DTypeLike = np.float64
) -> dolfinx.mesh.Mesh:
    """Create a mesh of a single, irregular cell of size `scale`, that is curved if `order > 1`.

    Cells of dimension one and two are embedded in a space that is one dimension higher.
    """
    reference_nodes = basix.create_element(
        basix.ElementFamily.P,
        getattr(basix.CellType, cell_type),
        order,
        basix.LagrangeVariant.gll_warped,
    ).points
    num_nodes, tdim = reference_nodes.shape
    gdim = min(tdim + 1, 3)
    nodes = np.zeros((num_nodes, gdim))
    nodes[:, :tdim] = reference_nodes
    nodes += 0.1 * np.random.RandomState(3).rand(num_nodes, gdim)
    return dolfinx.mesh.create_mesh(
        MPI.COMM_SELF,
        cells=np.arange(num_nodes, dtype=np.int64).reshape(1, -1),
        x=(scale * nodes).astype(dtype),
        e=ufl.Mesh(basix.ufl.element("Lagrange", cell_type, order, shape=(gdim,), dtype=dtype)),
    )


def push_forward(mesh: dolfinx.mesh.Mesh, reference_points: npt.NDArray, derivatives: int = 0):
    """Tabulate the coordinate map (and its derivatives) of the first cell of the mesh."""
    element = mesh.ufl_domain().ufl_coordinate_element().sub_elements[0]
    nodes = mesh.geometry.x[fenicsx_compat.dofmap(mesh)[0]][:, : mesh.geometry.dim]
    return element.tabulate(derivatives, reference_points) @ nodes


@pytest.mark.parametrize("project", [closest_point_projection, _closest_point_projection])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_default_tolerances(dtype, project):
    mesh = create_irregular_cell("tetrahedron", 1, dtype=dtype)
    reference_point = np.array([[0.1, 0.2, 0.3]], dtype=dtype)
    point = push_forward(mesh, reference_point)[0].astype(dtype)

    closest_point, closest_ref = project(mesh, np.zeros(1, dtype=np.int32), point)

    # The point is inside the cell, and is therefore its own projection
    tol = 10 * np.sqrt(np.finfo(dtype).eps)
    np.testing.assert_allclose(closest_point, point, atol=tol)
    np.testing.assert_allclose(closest_ref, reference_point, atol=tol)


@pytest.mark.parametrize("project", [closest_point_projection, _closest_point_projection])
@pytest.mark.parametrize("scale", [1e-4, 1e-3, 1e-2, 1e3])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize(
    "cell_type", ["interval", "triangle", "quadrilateral", "tetrahedron", "hexahedron"]
)
def test_projection_is_independent_of_length_unit(cell_type, order, scale, project):
    """Scaling the cell and the points should not change the reference coordinates."""
    unit_mesh = create_irregular_cell(cell_type, order)
    mesh = create_irregular_cell(cell_type, order, scale=scale)
    tdim, gdim = mesh.topology.dim, mesh.geometry.dim

    # Points on the cell, close to the cell and away from it
    rand = np.random.RandomState(5)
    num_points = 30
    reference_points = rand.dirichlet(np.ones(tdim + 1), num_points)[:, :tdim]
    offset = rand.normal(size=(num_points, gdim))
    points_on_cell = push_forward(unit_mesh, reference_points)[0]
    points = np.vstack([points_on_cell, points_on_cell + 0.1 * offset, points_on_cell + offset])
    cells = np.zeros(len(points), dtype=np.int32)

    tol_x = 1e-8
    # The tolerance on the distance is the only one that has a length unit
    options = {"tol_x": tol_x, "tol_dist": 0.0}
    unit_closest, unit_ref = project(unit_mesh, cells, points, **options)
    closest, ref = project(mesh, cells, scale * points, **options)

    np.testing.assert_allclose(ref, unit_ref, atol=10 * tol_x)
    np.testing.assert_allclose(closest / scale, unit_closest, atol=10 * tol_x)
    if order == 1:
        # The projection onto a curved cell might have several local minima
        np.testing.assert_allclose(closest[:num_points] / scale, points_on_cell, atol=100 * tol_x)


@pytest.mark.parametrize("project", [closest_point_projection, _closest_point_projection])
@pytest.mark.parametrize("distance", [1.0, 10.0, 1e3])
@pytest.mark.parametrize("scale", [1e-3, 1.0])
def test_distant_point_curved_cell(scale, distance, project):
    """The decrease of the distance is much smaller than the distance itself for these points."""
    mesh = create_irregular_cell("triangle", 2, scale=scale)
    center = push_forward(mesh, np.array([[1 / 3, 1 / 3]]))[0]
    direction = np.random.RandomState(4).normal(size=(100, 3))
    direction /= np.linalg.norm(direction, axis=1).reshape(-1, 1)
    points = center + distance * scale * direction

    _, closest_ref = project(mesh, np.zeros(len(points), dtype=np.int32), points)

    # At a minimum, a projected step along the negative gradient does not move the point
    surface_points, *tangents = push_forward(mesh, closest_ref, derivatives=1)
    J = np.stack(tangents, axis=-1)
    gradient = np.einsum("pij,pi->pj", J, surface_points - points)
    # Largest eigenvalue of the Hessian for a point at this distance
    hessian_scale = (1 + distance) * scale**2
    for x, g in zip(closest_ref, gradient):
        np.testing.assert_allclose(project_onto_simplex(x - g / hessian_scale), x, atol=1e-6)
