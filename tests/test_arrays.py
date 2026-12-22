"""Meshes as arrays: a gmsh model's (`gmsh_arrays`), its periodic ends checked, written and
read by dolfin; `io`'s conversion to dolfin and back, which leaves a tmp.h5 that is not its
own alone."""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _square(dim, periodic):
    """The unit box, a hole in it in 2D, meshed with gmsh."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        if dim == 2:
            hole = occ.addDisk(0.5, 0.5, 0, 0.2, 0.2)
            occ.cut([(2, occ.addRectangle(0, 0, 0, 1, 1))], [(2, hole)])
        else:
            occ.addBox(0, 0, 0, 1, 1, 1)
        occ.addPoint(0.5, 0.5, 0)                          # in no cell
        occ.synchronize()
        eps, top = 1e-6, float(dim == 3)
        ends = [gmsh.model.getEntitiesInBoundingBox(x - eps, -eps, -eps, x + eps, 1 + eps,
                                                    top + eps, dim - 1)[0][1] for x in (0, 1)]
        if periodic:
            gmsh.model.mesh.setPeriodic(dim - 1, [ends[1]], [ends[0]],
                                        [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        else:
            for _, p in gmsh.model.getBoundary([(dim - 1, ends[1])], recursive=True):
                gmsh.model.mesh.setSize([(0, p)], 0.05)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.2)
        gmsh.model.mesh.generate(dim)
        from meshtools.gmsh_arrays import mesh_arrays
        return mesh_arrays(dim)
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("dim, volume", [(2, 1 - np.pi * 0.04), (3, 1.0)])
def test_gmsh_arrays(dim, volume):
    pytest.importorskip("gmsh")
    from meshtools.gmsh_arrays import check_periodic
    nodes, cells = _square(dim, True)
    assert nodes.shape[1] == dim and np.array_equal(np.unique(cells), np.arange(len(nodes)))
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    measure = np.abs(np.linalg.det(edges)).sum() / (2 if dim == 2 else 6)
    assert measure == pytest.approx(volume, rel=2e-2 if dim == 2 else 1e-12)
    check_periodic(nodes, 0, 0.0, 1.0)
    moved = nodes.copy()
    end = np.flatnonzero(nodes[:, 0] > 1 - 1e-9)[0]
    moved[end, 1] += 1e-3
    for bad in (moved, _square(dim, False)[0]):
        with pytest.raises(ValueError, match="not periodic along axis 0"):
            check_periodic(bad, 0, 0.0, 1.0)


def test_gmsh_arrays_read_by_dolfin(tmp_path):
    pytest.importorskip("gmsh")
    df = pytest.importorskip("dolfin")
    from feluga.dolfin_layout import write_mesh_arrays
    nodes, cells = _square(2, True)
    write_mesh_arrays(str(tmp_path / "mesh.h5"), nodes, cells)
    mesh = df.Mesh()
    with df.HDF5File(mesh.mpi_comm(), str(tmp_path / "mesh.h5"), "r") as h5:
        h5.read(mesh, "mesh", False)
    assert (mesh.num_vertices(), mesh.num_cells()) == (len(nodes), len(cells))
    assert np.array_equal(np.sort(mesh.coordinates(), axis=0), np.sort(nodes, axis=0))


ROUND_TRIP = """
import numpy as np, dolfin as df
from meshtools.io import dolfin_to_numpy, numpy_to_dolfin
nodes = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [2., 0.], [2., 1.]])
cells = np.array([[0, 1, 2], [1, 2, 3], [1, 3, 4], [3, 4, 5]])
mesh = numpy_to_dolfin(nodes, cells)
back, _ = dolfin_to_numpy(mesh)
assert np.array_equal(np.unique(back, axis=0), np.unique(nodes, axis=0))
assert abs(df.assemble(df.Constant(1) * df.dx(mesh)) - 2) < 1e-12
"""


@pytest.mark.parametrize("ranks", [1, 2])
def test_dolfin_round_trip(tmp_path, ranks):
    pytest.importorskip("dolfin")
    (tmp_path / "tmp.h5").write_text("another script's")
    argv = (["mpirun", "-n", str(ranks)] if ranks > 1 else []) + [sys.executable, "-c", ROUND_TRIP]
    # without this process's own MPI settings, which mpirun would take for its parent's
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run(argv, capture_output=True, text=True, cwd=tmp_path, env=env, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert [p.name for p in tmp_path.iterdir()] == ["tmp.h5"]
    assert (tmp_path / "tmp.h5").read_text() == "another script's"
