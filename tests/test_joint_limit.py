"""--joint_torque_limit: same torques, but the motors keep their damping while they saturate. CPU only."""
import mujoco, numpy as np
from xmimic.config import Config
from xmimic.model import load_model

def step(m, meta, qd):
    d = mujoco.MjData(m); d.qpos[:] = m.qpos0; d.qpos[2] = 3.0
    q, v, a = (np.asarray(meta[k]) for k in ("qpos_adr", "dof_adr", "actuator_of_joint"))
    d.qpos[q] = np.asarray(meta["default_joint_pos"]); d.qvel[v] = qd; d.ctrl[a] = d.qpos[q] + 5.0  # far beyond the limit
    mujoco.mj_step(m, d); return d.qvel[v].copy(), d.qfrc_actuator[v].copy()

def main():
    (m0, meta), (m1, _) = load_model(), load_model(joint_torque_limit=True)
    assert m0.actuator_forcelimited.all() and not m1.actuator_forcelimited.any()
    assert Config().joint_torque_limit == 0
    (v0, f0), (v1, f1) = step(m0, meta, 1.0), step(m1, meta, 1.0)
    assert np.allclose(f0, f1), "the torque itself must stay the same"
    print("joint speed after one saturated step, old and new, mean: %.4f %.4f rad/s, largest difference %.4f" % (v0.mean(), v1.mean(), abs(v0 - v1).max()))
    assert abs(v0 - v1).max() > 1e-3, "the damping must make a difference while a motor saturates"
    for n in (1,):  # below the limit nothing changes
        d = []
        for m in (m0, m1):
            x = mujoco.MjData(m); x.qpos[:] = m.qpos0; x.qpos[2] = 3.0; q, a = np.asarray(meta["qpos_adr"]), np.asarray(meta["actuator_of_joint"])
            x.qpos[q] = np.asarray(meta["default_joint_pos"]); x.ctrl[a] = x.qpos[q] + 0.01; mujoco.mj_step(m, x); d.append(x.qvel.copy())
        assert np.array_equal(*d)
    print("JOINT_LIMIT_OK")

if __name__ == "__main__":
    main()
