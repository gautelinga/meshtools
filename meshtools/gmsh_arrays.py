"""The mesh of the current gmsh model as arrays, for `feluga.dolfin_layout.write_mesh_arrays`
(dolfin's HDF5 layout, which dolfin and DOLFINx solvers read).

    gmsh.model.mesh.generate(2)
    nodes, cells = mesh_arrays(2)
    check_periodic(nodes, 0, -L / 2, L / 2)
    write_mesh_arrays("mesh.h5", nodes, cells)

Needs gmsh (its Python API), numpy and scipy, not dolfin.
"""
import numpy as np


def mesh_arrays(dim):
    """The current gmsh model's triangles (`dim` 2, in the plane z = 0) or tetrahedra (3) as
    (nodes, cells): coordinates, `dim` columns, and indices into them. Nodes in no cell (the
    geometry's points, disk centres say) are left out."""
    import gmsh
    tags, x, _ = gmsh.model.mesh.getNodes()
    _, cell_tags = gmsh.model.mesh.getElementsByType({2: 2, 3: 4}[dim])
    if len(cell_tags) == 0:
        raise ValueError("mesh_arrays: the gmsh model has no {}".format(
            {2: "triangles", 3: "tetrahedra"}[dim]))
    used, cells = np.unique(np.asarray(cell_tags, dtype=np.int64), return_inverse=True)
    row = np.empty(int(max(tags)) + 1, dtype=np.int64)
    row[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
    return np.reshape(x, (-1, 3))[row[used], :dim], cells.reshape(-1, dim + 1)


def check_periodic(nodes, axis, lower, upper, tol=1e-9):
    """Raise ValueError unless the nodes on the plane `lower` of `axis` are those on `upper`,
    moved along the axis, to within `tol`."""
    from scipy.spatial import cKDTree
    ends = [np.delete(nodes[np.abs(nodes[:, axis] - at) < tol], axis, axis=1)
            for at in (lower, upper)]
    same = len(ends[0]) == len(ends[1]) > 0
    if same:
        far, image = cKDTree(ends[1]).query(ends[0])
        same = far.max() < tol and len(np.unique(image)) == len(image)
    if not same:
        raise ValueError("the mesh is not periodic along axis {}: {} nodes at {}, {} at {}"
                         .format(axis, len(ends[0]), lower, len(ends[1]), upper))
