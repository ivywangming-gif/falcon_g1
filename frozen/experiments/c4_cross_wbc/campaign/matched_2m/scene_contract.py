"""Historical straight-push plant with only authored scene obstacles removed."""
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD_RUN = ROOT.parents[1] / "runs/G1_RA_L_MUJOCO_SIM2SIM_20261104T195410+0800"
SOURCE_RUN = ROOT.parents[1] / "runs/G1_NEW_BOX_ACCESS_AWARE_FIG3_20261109T171450+0800"
SOURCE_SCENE = SOURCE_RUN / "artifacts/models/new_box_2kg_access_aware.xml"
C4 = ROOT / "frozen_c4/checkpoint/checkpoint_3100.pt"
FALCON = OLD_RUN / "models/falcon_g1_29dof.onnx"
GOLDEN = ROOT / "frozen_c4/config/golden_q_upper.json"
CONFIG = OLD_RUN / "config/g1_29dof_falcon.yaml"

for folder in (SOURCE_RUN / "scripts", OLD_RUN / "scripts"):
    sys.path.insert(0, str(folder))

import mujoco_campaign as mc
import mujoco_stages_isaac_gate as orig


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(mc.jsonable(data), indent=2, allow_nan=False) + "\n")


def build(path):
    tree = ET.parse(SOURCE_SCENE)
    world = tree.find("worldbody")
    obstacles = [g for g in world.findall("geom") if g.get("name", "").startswith("obstacle_")]
    assert len(obstacles) == 3
    for geom in obstacles:
        world.remove(geom)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def compiled(model, path):
    bid = model.body("push_box").id
    geom = model.geom("push_box_geom").id
    floor = model.geom("floor").id
    pair = model.pair("floor_push_box").id
    assert {int(model.pair_geom1[pair]), int(model.pair_geom2[pair])} == {geom, floor}
    dims = 2 * model.geom_size[geom]
    np.testing.assert_array_equal(dims, [1.12, .545, .97])
    np.testing.assert_array_equal(model.pair_friction[pair], [.5, .5, .0001, .0001, .0001])
    np.testing.assert_array_equal(model.body_ipos[bid], np.zeros(3))
    assert model.body_mass[bid] == 2 and model.pair_dim[pair] == 3
    np.testing.assert_allclose(model.body_inertia[bid], 2 / 12 * (sum(dims**2) - dims**2), rtol=0, atol=1e-10)
    geom_names = [model.geom(i).name for i in range(model.ngeom)]
    assert not any(name.startswith("obstacle_") for name in geom_names)
    include = Path(ET.parse(path).find("include").get("file"))
    return {
        "engine": mj.__version__, "source_xml": str(SOURCE_SCENE), "source_xml_sha256": sha(SOURCE_SCENE),
        "scene_sha256": sha(path), "robot_include": str(include), "robot_include_sha256": sha(include),
        "box_dimensions_m": dims.tolist(), "box_mass_kg": model.body_mass[bid],
        "box_inertia_kg_m2": model.body_inertia[bid].tolist(),
        "box_com_local_m": model.body_ipos[bid].tolist(),
        "box_floor_pair_friction": model.pair_friction[pair].tolist(),
        "box_floor_pair_condim": model.pair_dim[pair], "box_floor_pair_solref": model.pair_solref[pair],
        "box_floor_pair_solimp": model.pair_solimp[pair], "obstacles": [],
        "gravity_mps2": model.opt.gravity, "timestep_s": model.opt.timestep,
        "integrator": int(model.opt.integrator), "solver": int(model.opt.solver),
        "solver_iterations": int(model.opt.iterations), "solver_tolerance": model.opt.tolerance,
        "cone": int(model.opt.cone), "body_names": [model.body(i).name for i in range(model.nbody)],
        "geom_names": geom_names, "geom_friction": model.geom_friction.tolist(),
        "geom_contype": model.geom_contype.tolist(), "geom_conaffinity": model.geom_conaffinity.tolist(),
        "robot_body_mass_kg": model.body_mass[1:bid].tolist(),
        "robot_body_inertia_kg_m2": model.body_inertia[1:bid].tolist(),
        "joint_damping": model.dof_damping.tolist(), "joint_frictionloss": model.dof_frictionloss.tolist(),
        "joint_armature": model.dof_armature.tolist(), "gear": model.actuator_gear.tolist(),
        "joint_position_range_rad": model.jnt_range.tolist(), "joint_position_limited": model.jnt_limited.tolist(),
        "actuator_names": [model.actuator(i).name for i in range(model.nu)],
        "actuator_ctrl_limited": model.actuator_ctrllimited.tolist(), "actuator_ctrlrange": model.actuator_ctrlrange.tolist(),
        "actuator_force_limited": model.actuator_forcelimited.tolist(), "actuator_forcerange": model.actuator_forcerange.tolist(),
    }


def initial(plant, q, seed, face="rear"):
    old = orig.load_historical_static_contract()
    dims = 2 * plant.model.geom_size[plant.model.geom("push_box_geom").id]
    box_start = old["box_center"].copy()
    box_start[2] = dims[2] / 2
    yaw = orig.quat_yaw(old["box_quat"])
    root_pose = orig.historical_static_face_root(np.r_[old["root_pos"], old["root_quat"]],
                                                np.r_[box_start, old["box_quat"]], face, dims)
    # Both systems receive the same root/box transform. For repeat trials,
    # sample small common robot stance offsets with the box reference held fixed.
    rng = np.random.default_rng(seed)
    delta = np.zeros(3) if seed == 4046 else rng.uniform([-.003, -.004, -.004], [.001, .004, .004])
    root_pose[:2] += delta[:2]
    root_pose[3:7] = orig.quat_mul(orig.zquat(delta[2]), root_pose[3:7])
    plant.reset(root_pose[:3], root_pose[3:7], q, box_center=box_start, box_yaw=yaw)
    plant.disable_support()
    launch = orig.startup_geometry_audit(plant, {"initialization_mode": f"STATIC_HISTORICAL_{face.upper()}_PUSH_ROOT_BOX_START"})
    box_geom = plant.model.geom("push_box_geom").id
    wrists = {}
    for idx in range(plant.model.ngeom):
        bid = plant.model.geom_bodyid[idx]
        name = plant.model.body(bid).name
        if name in ("left_wrist_yaw_link", "right_wrist_yaw_link") and plant.model.geom_contype[idx]:
            wrists[name] = float(mj.mj_geomDistance(plant.model, plant.data, idx, box_geom, 1., None))
    launch.update({
        "initial_full_robot_q": np.asarray(q).tolist(), "initial_qvel": plant.data.qvel.tolist(),
        "initial_root_pose": root_pose.tolist(), "initial_box_pose": plant.data.qpos[plant.box_qadr:].tolist(),
        "initial_wrist_box_distance_m": wrists, "common_stance_perturbation_xy_yaw": delta,
        "static_template_sha256": old["sha256"], "static_template": str(orig.HISTORICAL_STATIC_CONTRACT_PATH),
        "face": face,
    })
    return launch
