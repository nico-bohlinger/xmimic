"""--newton_contacts: off by default, hulls from our own meshes, inside the full hulls, one contact per pair of meshes. CPU only."""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import newton_hulls
from xmimic.config import Config
from xmimic.model import load_model
from xmimic.newton_contacts import HULLS, used


def corners(m, g):
    """The vertices of the mesh of geom g in the frame of its body."""
    i, R = m.geom_dataid[g], np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    return m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ R.reshape(3, 3).T + m.geom_pos[g]


def main():
    assert Config().newton_contacts == 0
    made, stored = newton_hulls.hulls(), np.load(HULLS)
    assert set(made) == set(stored.files) and all(np.array_equal(made[k], stored[k]) for k in made)
    assert newton_hulls.sha256(made) == newton_hulls.SHA256, "the hulls that Newton 1.8 holds"
    ways = np.random.default_rng(0).normal(size=(500, 3))
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    for full_sc in (False, True):
        (a, _), (b, _) = load_model(full_sc=full_sc), load_model(full_sc=full_sc, newton_contacts=True)
        assert not used(a) and used(b)
        meshes = [g for g in range(a.ngeom) if a.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and a.geom_group[g] != 1]
        assert len(meshes) == len(made) == 24 and all(b.mesh_vertnum[b.geom_dataid[g]] == 64 for g in meshes)
        gap = np.array([(corners(a, g) @ ways.T).max(0) - (corners(b, g) @ ways.T).max(0) for g in meshes])
        assert gap.min() > -1e-5 and gap.max() < 0.05, "the new hulls lie inside the old ones"
        for f in ("body_mass", "body_inertia", "body_ipos", "geom_type", "geom_contype", "geom_conaffinity", "geom_solref", "geom_friction"):
            assert np.allclose(getattr(a, f), getattr(b, f), atol=1e-7), f
    print("NEWTON_CONTACTS_OK, the new surface lies %.2f cm inside the old one on average, at most %.2f cm" % (100 * gap.mean(), 100 * gap.max()))


if __name__ == "__main__":
    main()
