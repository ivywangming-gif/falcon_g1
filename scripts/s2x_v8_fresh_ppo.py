#!/usr/bin/env python3
"""Fresh S2X V8 privileged teacher PPO smoke (20 updates, no old resume)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V6 = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"


def parse():
    p = argparse.ArgumentParser(); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--num-envs", type=int, default=1024); p.add_argument("--updates", type=int, default=20); p.add_argument("--seed", type=int, default=20260824); return p.parse_args()


A=parse(); A.run_root=A.run_root.resolve(); A.run_root.mkdir(parents=True,exist_ok=True)
os.environ["S2X_V6_RESET_UPPER_OLD"]="1"; os.environ["S2X_V6_BOX_CENTER_X"]="1.8"
# Train mode disables cameras; the evaluation process creates the required
# front/side/top-down videos later from deterministic actor means.
sys.argv=["s2x_vofa_g1_clean_teacher_v6.py","--mode","train","--run-root",str(A.run_root/"v6_import"),"--num-envs",str(A.num_envs),"--updates",str(A.updates),"--seed",str(A.seed)]


def load():
    spec=importlib.util.spec_from_file_location("v8_ppo_v6",str(V6)); m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; assert spec.loader is not None; spec.loader.exec_module(m); return m


def install_contract(m, env):
    import torch
    prox=torch.as_tensor(m.PROXIMAL_ARM_UPPER_INDICES,device=env.device,dtype=torch.long)
    def pre(self, actions):
        if actions.shape[-1] != 11: raise RuntimeError(f"V8_ACTION_SHAPE:{actions.shape}")
        self.raw_high_action=actions.clone(); self.previous_physical_high_action=self.physical_high_action.clone()
        raw=actions[:,:3]; command=torch.stack((0.7*raw[:,0],torch.zeros_like(raw[:,1]),1.6*raw[:,2]),-1)
        lo=torch.as_tensor(self.command_ranges.minimum,device=self.device); hi=torch.as_tensor(self.command_ranges.maximum,device=self.device); command=torch.maximum(torch.minimum(command,hi),lo)
        delta=.25*actions[:,3:]; qraw=self.old_upper.clone(); qraw[:,prox]=qraw[:,prox]+delta; qref=torch.maximum(torch.minimum(qraw,self.q_upper[15:]),self.q_lower[15:])
        self.command=command; self.q_ref_upper=qref; self.physical_high_action=torch.cat((command,delta),-1); self.clip_fraction=((command!=raw).any(-1).float()+(qref!=qraw).any(-1).float())/2
        frame=self._native_frame(); self.native_history=torch.roll(self.native_history,shifts=-1,dims=1); self.native_history[:,-1]=frame; self.native_action=self.low_policy(self.native_history.reshape(self.num_envs,-1))
        target=self.default.unsqueeze(0).expand(self.num_envs,-1).clone(); target[:,:15]=self.default[:15]+.25*self.native_action[:,:15]; target[:,15:]=self.q_ref_upper+.25*self.native_action[:,15:]; target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]
    env._pre_physics_step=types.MethodType(pre,env)
    def obs(self):
        root_p=self.robot.data.root_pos_w; root_q=self.robot.data.root_quat_w; box_p=self.box.data.root_pos_w; box_q=self.box.data.root_quat_w; sph=self._sphere_centers()
        sph_rel=m.quat_rotate_inverse(root_q[:,None,:].expand(-1,2,-1),sph-box_p[:,None,:]).reshape(self.num_envs,6)
        obj_rot=torch.bmm(m.quat_matrix(root_q).reshape(self.num_envs,3,3).transpose(1,2),m.quat_matrix(box_q).reshape(self.num_envs,3,3)).reshape(self.num_envs,9)
        # V8 actor geometry is uniformly robot-base frame: goal is measured
        # from the base, not accidentally from the object.
        goal_rel=m.quat_rotate_inverse(root_q,self.goal_world-root_p)[:,:2]
        q=self.robot.data.joint_pos[:,self.to_official]; dq=self.robot.data.joint_vel[:,self.to_official]; pi=torch.as_tensor(m.PROXIMAL_ARM_UPPER_INDICES,device=self.device,dtype=torch.long)
        actor=m.build_actor_observation({"left_right_ee_object_relative_position_b":sph_rel,"object_rotation_matrix_b":obj_rot,"controlled_proximal_arm_q":q[:,15:][:,pi],"controlled_proximal_arm_dq":dq[:,15:][:,pi],"base_linear_velocity_b":self.robot.data.root_lin_vel_b,"base_angular_velocity_b":self.robot.data.root_ang_vel_b,"projected_gravity_b":self.robot.data.projected_gravity_b,"relative_goal_xy_b":goal_rel,"previous_physical_high_level_action":self.physical_high_action})
        mat=self._box_contact_matrix(); pair=mat[:,[self.left_contact_id,self.right_contact_id]]; c=(torch.linalg.vector_norm(pair,dim=-1).amax(-1)>.25).float().unsqueeze(-1); obj_com=m.quat_rotate_inverse(root_q,box_p-root_p); obj_lin=m.quat_rotate_inverse(root_q,self.box.data.root_lin_vel_w); obj_ang=m.quat_rotate_inverse(root_q,self.box.data.root_ang_vel_w)
        critic=m.build_privileged_critic_observation(actor,{"object_contact_flag":c,"object_com_b":obj_com,"object_mass_kg":torch.full((self.num_envs,1),5.,device=self.device),"object_dimensions_m":torch.tensor(m.BOX_DIMS,device=self.device).expand(self.num_envs,-1),"object_linear_velocity_b":obj_lin,"object_angular_velocity_b":obj_ang})
        return actor,critic
    env.actor_critic_obs=types.MethodType(obs,env)
    def getobs(self):
        a,c=self.actor_critic_obs(); return {"policy":a,"critic":c}
    env._get_observations=types.MethodType(getobs,env)


def main():
    m=load(); import torch
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    env=m.build_env(A.num_envs,"train"); install_contract(m,env)
    m.ARGS.updates=A.updates; m.ARGS.num_envs=A.num_envs; m.ARGS.run_root=A.run_root
    contract={"schema":"S2X_VOFA_G1_V8_FRONT_GOAL_REPRODUCTION","fresh_initialization":True,"no_checkpoint_loaded":True,"actor":{"mlp":[53,256,128,128,11],"action_dim":11},"critic":{"mlp":[67,256,256,128,1],"obs_dim":67},"ppo":{"actor_lr":2e-5,"critic_lr":2e-5,"gamma":.995,"gae_lambda":.95,"entropy_coef":0.,"initial_logstd":-2.9,"horizon":32,"mini_epochs":10,"bound_coef":1.0,"num_envs":A.num_envs},"timing":{"physics_hz":200,"falcon_hz":50,"high_level_hz":50,"history_length":5},"action_adapter":{"vx":"0.7*a_vx","vy":"0.0*a_vy","wz":"1.6*a_wz","upper":"q_ref=approved_nominal+0.25*a_proximal8","wrist":"fixed","tanh":False,"slew":False,"fidelity":"RECONSTRUCTED_FROM_OFFICIAL_CONFIG"},"task":{"robot_xy":[0.,0.],"box_xy":[1.8,0.],"goal_xy":[3.,0.],"box_dims":[1.4,.7,.8],"mass_kg":5.,"friction":.15,"goal_radius_m":.30,"success_hold_s":2.,"episode_limit_s":30.},"goal_marker":"visual_only_noncolliding","low_level":"VERIFIED_OFFICIAL_G1_FALCON_ONNX"}
    (A.run_root/"V8_TRAIN_CONTRACT.json").write_text(json.dumps(contract,indent=2)+"\n")
    result=m.train_fresh(env); (A.run_root/"V8_TRAIN_RESULT.json").write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2))


if __name__=="__main__":
    try: main()
    except Exception as e:
        (A.run_root/"V8_TRAIN_FAILURE.json").write_text(json.dumps({"type":type(e).__name__,"error":str(e)},indent=2)); raise
