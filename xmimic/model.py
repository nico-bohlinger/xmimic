"""The Unitree G1 tracking scene as a MuJoCo model, with the simulation options BlinkMimic applies at runtime.

``assets/g1/scene.xml`` and ``meta.json`` were exported from BlinkMimic's mjlab scene (tools/export_g1_from_blinkmimic.py);
the meshes are downloaded by tools/download_data.sh. The XML prints floats with about 7 significant digits, so the fields
it rounds (actuator gains, control ranges, armature, masses, inertias) are restored from the exact values in meta.json:
every compared model array then matches mjlab's.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "g1"

_WELDED_EXCLUDES = (
    ("robot/head_link", "robot/left_shoulder_pitch_link"),
    ("robot/head_link", "robot/logo_link"),
    ("robot/head_link", "robot/right_shoulder_pitch_link"),
    ("robot/left_hip_pitch_link", "robot/pelvis_contour_link"),
    ("robot/left_shoulder_pitch_link", "robot/logo_link"),
    ("robot/logo_link", "robot/right_shoulder_pitch_link"),
    ("robot/pelvis_contour_link", "robot/right_hip_pitch_link"),
)


def fullsc_xml(xml_text: str) -> str:
    """Enable contype=1 on every collision geom BEFORE MJCF compile and exclude the 7 zero-DoF welded pairs (402 total)."""
    def repl(m):
        tag = m.group(0)
        if 'conaffinity="0"' in tag or 'group="1"' in tag:
            return tag
        return tag.replace('contype="0"', 'contype="1"')
    out = re.sub(r"<geom\b[^>]*/>", repl, xml_text)
    excl = "\n".join(f'    <exclude body1="{a}" body2="{b}"/>' for a, b in _WELDED_EXCLUDES)
    if "<contact>" in out:
        return out.replace("<contact>", f"<contact>\n{excl}", 1)
    return out.replace("</mujoco>", f"  <contact>\n{excl}\n  </contact>\n</mujoco>", 1)


def load_meta(path: Path = ASSETS) -> dict:
    """Robot metadata: joint and body order, actuators, default pose, action scale, domain randomization, solver options."""
    return json.loads((path / "meta.json").read_text())


def load_model(path: Path = ASSETS, trust_xml: bool = False, full_sc: bool = False, train_friction: float = -1.0,
               joint_torque_limit: bool = False, newton_contacts: bool = False) -> tuple[mujoco.MjModel, dict]:
    """(MjModel with BlinkMimic's solver options and exact parameter values, metadata).

    Guards against silent mismatches between ``scene.xml`` and ``meta["exact"]`` (e.g., if PD gains or masses are
    edited in ``scene.xml`` without regenerating ``meta.json``). Pass ``trust_xml=True`` to keep XML values as-is.
    When ``full_sc=True``, compiles with contype=1 on all robot collision geoms and excludes the 7 welded-body pairs
    to match MimicNow's 402 body pairs.
    ``joint_torque_limit=True`` limits the torque at the joints only, as MimicNow's simulator does. The scene has the same
    limit at the actuators too, and there MuJoCo Warp drops the motor's damping from the implicit step while it saturates.
    ``newton_contacts=True`` takes the collision hulls and the contact rules of MimicNow's simulator (newton_contacts.py).
    """
    import os
    if not (path / "assets" / "meshes").is_dir():
        raise FileNotFoundError(f"G1 meshes not found in {path / 'assets' / 'meshes'}: run tools/download_data.sh first")
    meta = load_meta(path)
    if full_sc or newton_contacts:
        from .newton_contacts import scene

        xml = (path / "scene.xml").read_text()
        xml = fullsc_xml(xml) if full_sc else xml
        xml = scene(xml) if newton_contacts else xml
        cwd = os.getcwd()
        os.chdir(path)
        try:
            m = mujoco.MjModel.from_xml_string(xml)
        finally:
            os.chdir(cwd)
    else:
        m = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    s = meta["sim"]
    m.opt.timestep = s["timestep"]
    m.opt.integrator = s["integrator"]
    m.opt.cone = s["cone"]
    m.opt.solver = s["solver"]
    m.opt.iterations = s["iterations"]
    m.opt.tolerance = s["tolerance"]
    m.opt.ls_iterations = s["ls_iterations"]
    m.opt.ls_tolerance = s["ls_tolerance"]
    m.opt.ccd_iterations = s["ccd_iterations"]
    m.opt.impratio = s["impratio"]
    if not trust_xml:
        for field, value in meta["exact"].items():
            cur = np.asarray(getattr(m, field), dtype=np.float64)
            exact = np.asarray(value, dtype=np.float64).reshape(cur.shape)
            if not np.allclose(cur, exact, rtol=1e-4, atol=1e-4):
                diff = float(np.abs(cur - exact).max())
                raise ValueError(
                    f"scene.xml and meta.json['exact']['{field}'] disagree (max diff {diff:.3e} > 1e-4). "
                    "Regenerate meta.json after editing scene.xml, or pass --trust_xml 1 to use XML values."
                )
            getattr(m, field)[:] = exact
    if joint_torque_limit:
        act = np.asarray(meta["actuator_of_joint"])
        jnt = m.actuator_trnid[act, 0]
        if not (m.jnt_actfrclimited[jnt].all() and np.array_equal(m.jnt_actfrcrange[jnt], m.actuator_forcerange[act])):
            raise ValueError("--joint_torque_limit: the joints of scene.xml do not carry the actuators' torque limits")
        m.actuator_forcelimited[act] = 0
    if train_friction >= 0.0:
        gg = meta.get("ground_geom_ids", [])
        if gg:
            m.geom_friction[np.asarray(gg), 0] = float(train_friction)
        else:
            m.geom_friction[m.geom_bodyid == 0, 0] = float(train_friction)
    return m, meta
