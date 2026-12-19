"""
Prototype: integrals on the interface Gamma_h with a measure that is
compiled once (compile_form) and rebuilt each iteration (create_form).

Checks (DOLFINx 0.9):
  1) Perimeter with the interface measure == perimeter with abs(jump(chi)).
  2) Orientation: int_{Gamma_h} x . n('+') == int_{Omega_h} div x = d |Omega_h|,
     which holds exactly for the staircase domain if '+' is inside Omega.
  3) The same after moving phi, without compiling again.

Run:  python proto_interface.py      and      mpirun -n 4 python proto_interface.py
"""

from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import (
    Function,
    functionspace,
    form,
    assemble_scalar,
    compile_form,
    create_form,
    compute_integration_domains,
    IntegralType,
    Expression as Expr_from_fem,
)
from dolfinx.mesh import create_unit_square, compute_incident_entities, GhostMode

comm = MPI.COMM_WORLD


# ---------------------------------------------------------------------------
# Interface functions (as they would go into formopt.py)
# ---------------------------------------------------------------------------
def cell_values_from_chi(chi):
    V0 = chi.function_space
    tdim = V0.mesh.topology.dim
    imap = V0.mesh.topology.index_map(tdim)
    num_cells = imap.size_local + imap.num_ghosts
    dofs = V0.dofmap.list[:num_cells, 0]
    return np.rint(chi.x.array[dofs]).astype(np.int32)


def tag_internal_boundary(msh, cell_values, tag0=0, tag1=1):
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim, tdim - 1)
    cells0 = np.flatnonzero(cell_values == tag0).astype(np.int32)
    cells1 = np.flatnonzero(cell_values == tag1).astype(np.int32)
    facets0 = compute_incident_entities(msh.topology, cells0, tdim, tdim - 1)
    facets1 = compute_incident_entities(msh.topology, cells1, tdim, tdim - 1)
    return np.intersect1d(facets0, facets1).astype(np.int32)


def interface_integration_entities(msh, facets, cell_values):
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    msh.topology.create_connectivity(tdim, tdim - 1)
    ents = compute_integration_domains(
        IntegralType.interior_facet, msh.topology, facets, tdim - 1
    )
    ents = np.asarray(ents, dtype=np.int32).reshape(-1, 4).copy()
    swap = cell_values[ents[:, 0]] < cell_values[ents[:, 2]]
    ents[swap] = ents[swap][:, [2, 3, 0, 1]]
    return ents.flatten()


def interface_entities(msh, chi):
    cell_values = cell_values_from_chi(chi)
    int_facets = tag_internal_boundary(msh, cell_values)
    return interface_integration_entities(msh, int_facets, cell_values)


def total(f):
    """Assemble a scalar form and sum over all processes."""
    return comm.allreduce(assemble_scalar(f), op=MPI.SUM)


# ---------------------------------------------------------------------------
# Mesh, level set and characteristic function
# ---------------------------------------------------------------------------
N = 800
domain = create_unit_square(comm, N, N, ghost_mode=GhostMode.shared_facet)
dim = domain.geometry.dim

V1 = functionspace(domain, ("CG", 1))
phi = Function(V1)

V0 = functionspace(domain, ("DG", 0))
chi = Function(V0)
chi_expr = Expr_from_fem(
    ufl.conditional(ufl.lt(phi, 0.0), 1.0, 0.0), V0.element.interpolation_points()
)


def set_circle(cx, cy, r):
    phi.interpolate(lambda x: np.sqrt((x[0] - cx) ** 2 + (x[1] - cy) ** 2) - r)
    chi.interpolate(chi_expr)
    chi.x.scatter_forward()


# ---------------------------------------------------------------------------
# Forms: compiled ONCE
# ---------------------------------------------------------------------------
dS = ufl.Measure("dS", domain=domain)  # all interior facets
dG = ufl.Measure("dS", domain=domain, subdomain_id=1)  # interface: id 1, no data
dx = ufl.Measure("dx", domain=domain)
n = ufl.FacetNormal(domain)
x = ufl.SpatialCoordinate(domain)
one = fem.Constant(domain, 1.0)

P_jump = form(abs(ufl.jump(chi)) * dS)  # reference: jump
area = form(chi * dx)

P_ufl = one * dG  # perimeter with the measure
F_ufl = ufl.dot(x("+"), n("+")) * dG  # flux of x through Gamma_h
cP = compile_form(comm, P_ufl)
cF = compile_form(comm, F_ufl)


def build(compiled, ents):
    """Attach the current interface entities: no compilation here."""
    subdomains = {IntegralType.interior_facet: [(1, ents)]}
    coeffs = {c: c for c in compiled.ufl_form.coefficients()}
    consts = {c: c for c in compiled.ufl_form.constants()}
    return create_form(compiled, [], domain, subdomains, coeffs, consts)


# ---------------------------------------------------------------------------
# Checks, for two positions of the circle
# ---------------------------------------------------------------------------
for k, (cx, cy) in enumerate([(0.5, 0.5), (0.4537, 0.5613)]):
    set_circle(cx, cy, 0.3)
    ents = interface_entities(domain, chi)

    p_meas = total(build(cP, ents))
    p_jump = total(P_jump)
    flux = total(build(cF, ents))
    a = total(area)

    if comm.rank == 0:
        print(f"\n--- position {k}: center ({cx}, {cy}), {comm.size} process(es)")
        print(f"perimeter (measure) = {p_meas:.12f}")
        print(
            f"perimeter (jump)    = {p_jump:.12f}   diff = {abs(p_meas - p_jump):.2e}"
        )
        print(f"flux x.n('+')       = {flux:.12f}")
        print(
            f"dim * area          = {dim * a:.12f}   diff = {abs(flux - dim * a):.2e}"
        )
        print(f"P_h / P = {p_meas / (2 * np.pi * 0.3):.4f}   (h = {1 / N})")
