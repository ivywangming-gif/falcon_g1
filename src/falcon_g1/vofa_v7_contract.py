"""S2X V7 official VOFA teacher reconstruction contract.

The full official teacher is 59 -> 13.  G1 adaptation removes only the two
T1 head q/dq pairs and two head previous-action channels, yielding 53 -> 11;
all retained first-layer/hidden/output weights are copied exactly.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import hashlib, json
import numpy as np
import torch
from torch import nn

OFFICIAL_CONFIG = Path('/root/autodl-tmp/robotics/runs/s2x_vofa_official_teacher_fidelity_lock_20260823/teacher_policy/config.yaml')
OFFICIAL_MODEL = Path('/root/autodl-tmp/robotics/runs/s2x_vofa_official_teacher_fidelity_lock_20260823/teacher_policy/nn/model.pth')
CONFIG_SHA = '0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7'
MODEL_SHA = '982863b94f625657fdd4330e581171ed6261328a1ab83c2f402440e8cb4b3796'
FULL_OBS_DIM=59; FULL_ACTION_DIM=13; FULL_CRITIC_DIM=73
V7_OBS_DIM=53; V7_ACTION_DIM=11; V7_CRITIC_DIM=67
HEAD_Q=2; HEAD_DQ=2; HEAD_PREV=2; HEAD_OUT=2
# Full 59-D order is fixed by the published config/task contract.
FULL_FIELD_SLICES={
 'base_lin':slice(0,3),'base_ang':slice(3,6),'gravity':slice(6,9),
 'previous_action':slice(9,22),'upper_q':slice(22,32),'upper_dq':slice(32,42),
 'ee_object':slice(42,48),'object_rotation':slice(48,57),'goal_xy':slice(57,59),
}
KEEP_INPUT_INDICES=np.array(list(range(0,12))+list(range(14,22))+list(range(24,32))+list(range(34,42))+list(range(42,59)),dtype=np.int64)
# This is the retained *T1* output order (head outputs removed).
KEEP_OUTPUT_INDICES=np.array([0,1,2]+list(range(5,13)),dtype=np.int64)
# The released T1 task's local URDF/config order is explicit: head(2), then
# each arm as shoulder-pitch, shoulder-roll, elbow-pitch, elbow-yaw.
T1_ARM_NAMES=(
 'left_shoulder_pitch','left_shoulder_roll','left_elbow_pitch','left_elbow_yaw',
 'right_shoulder_pitch','right_shoulder_roll','right_elbow_pitch','right_elbow_yaw')
T1_UPPER_NAMES=('head_yaw','head_pitch',*T1_ARM_NAMES)
PROXIMAL_NAMES=(
 'left_shoulder_pitch','left_shoulder_roll','left_shoulder_yaw','left_elbow',
 'right_shoulder_pitch','right_shoulder_roll','right_shoulder_yaw','right_elbow')
# Both permutations are involutions: G1 physical proximal order <-> retained
# T1 arm order. They are kept separately to make semantic boundaries explicit.
G1_PROX_TO_T1_ARM=(0,1,3,2,4,5,7,6)
T1_TO_G1_ARM=(0,1,3,2,4,5,7,6)
# Full 13-D T1 action -> physical G1 V7 action (lower3 + mapped arm8).
OUTPUT_MAP=(0,1,2,5,6,8,7,9,10,12,11)

def map_t1_arm_to_g1(x):
 x=torch.as_tensor(x)
 if x.shape[-1] != 8: raise ValueError(x.shape)
 return x[..., list(T1_TO_G1_ARM)]

def map_g1_arm_to_t1(x):
 x=torch.as_tensor(x)
 if x.shape[-1] != 8: raise ValueError(x.shape)
 return x[..., list(G1_PROX_TO_T1_ARM)]

def sha256(path):
 h=hashlib.sha256(); h.update(Path(path).read_bytes()); return h.hexdigest()

def expand_v7_to_full(x):
 """Insert zero head channels into a V7 observation."""
 x=torch.as_tensor(x)
 if x.shape[-1]!=V7_OBS_DIM: raise ValueError(x.shape)
 out=torch.zeros((*x.shape[:-1],FULL_OBS_DIM),dtype=x.dtype,device=x.device)
 out[...,KEEP_INPUT_INDICES]=x
 return out

def crop_full_obs(x):
 x=torch.as_tensor(x)
 if x.shape[-1]!=FULL_OBS_DIM: raise ValueError(x.shape)
 return x[...,KEEP_INPUT_INDICES]

def map_full_action(y):
 y=torch.as_tensor(y)
 if y.shape[-1]!=FULL_ACTION_DIM: raise ValueError(y.shape)
 return y[...,KEEP_OUTPUT_INDICES]

class FullOfficialActor(nn.Module):
 def __init__(self):
  super().__init__(); self.actor=nn.Sequential(nn.Linear(59,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,13)); self.logstd=nn.Parameter(torch.full((1,13),-2.9))
 def forward(self,x): return self.actor(x)

class FullOfficialCritic(nn.Module):
 def __init__(self):
  super().__init__(); self.critic=nn.Sequential(nn.Linear(73,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
 def forward(self,x): return self.critic(x)

class V7TransferredActor(nn.Module):
 def __init__(self):
  super().__init__(); self.actor=nn.Sequential(nn.Linear(53,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,11)); self.logstd=nn.Parameter(torch.full((1,11),-2.9))
 def forward(self,x): return self.actor(x)

class V7TransferredCritic(nn.Module):
 def __init__(self):
  super().__init__(); self.critic=nn.Sequential(nn.Linear(67,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
 def forward(self,x): return self.critic(x)

def load_official():
 payload=torch.load(OFFICIAL_MODEL,map_location='cpu',weights_only=False); return payload['model']

def transfer_weights():
 src=load_official(); a=V7TransferredActor(); c=V7TransferredCritic()
 with torch.no_grad():
  a.actor[0].weight.copy_(src['actor.0.weight'][:,KEEP_INPUT_INDICES]); a.actor[0].bias.copy_(src['actor.0.bias'])
  a.actor[2].weight.copy_(src['actor.2.weight']); a.actor[2].bias.copy_(src['actor.2.bias'])
  a.actor[4].weight.copy_(src['actor.4.weight']); a.actor[4].bias.copy_(src['actor.4.bias'])
  a.actor[6].weight.copy_(src['actor.6.weight'][KEEP_OUTPUT_INDICES]); a.actor[6].bias.copy_(src['actor.6.bias'][KEEP_OUTPUT_INDICES])
  c.critic[0].weight.copy_(src['critic.0.weight'][:,np.r_[KEEP_INPUT_INDICES, np.arange(59,73)] ]); c.critic[0].bias.copy_(src['critic.0.bias'])
  for i in (2,4,6): c.critic[i].weight.copy_(src[f'critic.{i}.weight']); c.critic[i].bias.copy_(src[f'critic.{i}.bias'])
  a.logstd.copy_(src['logstd'][:,KEEP_OUTPUT_INDICES])
 return src,a,c

def parity(n=4096,seed=20260824):
 torch.manual_seed(seed); src,a,c=transfer_weights(); full=FullOfficialActor(); full.load_state_dict({'actor.0.weight':src['actor.0.weight'],'actor.0.bias':src['actor.0.bias'],'actor.2.weight':src['actor.2.weight'],'actor.2.bias':src['actor.2.bias'],'actor.4.weight':src['actor.4.weight'],'actor.4.bias':src['actor.4.bias'],'actor.6.weight':src['actor.6.weight'],'actor.6.bias':src['actor.6.bias'],'logstd':src['logstd']})
 fullc=FullOfficialCritic(); fullc.load_state_dict({k:v for k,v in src.items() if k.startswith('critic.')})
 v7=torch.randn(n,V7_OBS_DIM); fullx=expand_v7_to_full(v7); actor_diff=(map_full_action(full(fullx))-a(v7)).abs().max().item()
 cp=torch.randn(n,V7_CRITIC_DIM); fullcp=torch.zeros(n,FULL_CRITIC_DIM); fullcp[:,:59]=expand_v7_to_full(cp[:,:53]); fullcp[:,59:]=cp[:,53:]; critic_diff=(fullc(fullcp)-c(cp)).abs().max().item()
 return {'actor_max_abs_output_diff':actor_diff,'critic_max_abs_output_diff':critic_diff,'pass':actor_diff<=1e-6 and critic_diff<=1e-6,'keep_input_indices':KEEP_INPUT_INDICES.tolist(),'keep_output_indices':KEEP_OUTPUT_INDICES.tolist(),'full_obs_dim':FULL_OBS_DIM,'v7_obs_dim':V7_OBS_DIM,'full_action_dim':FULL_ACTION_DIM,'v7_action_dim':V7_ACTION_DIM}

def schema():
 return {'full_obs_dim':59,'v7_obs_dim':53,'full_action_dim':13,'v7_action_dim':11,
  'full_field_order':['base_lin3','base_ang3','gravity3','previous_raw_action13','upper_q10','upper_dq10','ee_object_relative6','object_rotation9','goal_xy2'],
  'v7_field_order':['base_lin3','base_ang3','gravity3','previous_raw_action_lower3+T1_arm8','proximal_q_T1_order8','proximal_dq_T1_order8','ee_object_relative6','object_rotation9','goal_xy2'],
  'upper_order_full':list(T1_UPPER_NAMES), 't1_arm_order':list(T1_ARM_NAMES),
  'g1_physical_arm_order':list(PROXIMAL_NAMES),
  'g1_to_t1_arm_permutation':list(G1_PROX_TO_T1_ARM), 't1_to_g1_arm_permutation':list(T1_TO_G1_ARM),
  'g1_mapping':{'T1_head_yaw':'fixed_zero','T1_head_pitch':'fixed_zero','T1_left_shoulder_pitch':'G1_left_shoulder_pitch','T1_left_shoulder_roll':'G1_left_shoulder_roll','T1_left_elbow_pitch':'G1_left_elbow','T1_left_elbow_yaw':'G1_left_shoulder_yaw','T1_right_shoulder_pitch':'G1_right_shoulder_pitch','T1_right_shoulder_roll':'G1_right_shoulder_roll','T1_right_elbow_pitch':'G1_right_elbow','T1_right_elbow_yaw':'G1_right_shoulder_yaw'},
  'normalization':{'base_lin':1.0,'base_ang':1.0,'gravity':1.0,'previous_raw_action':'raw_policy_action_mapped_G1_to_T1','upper_q':'actual_minus_approved_old_reference_then_G1_to_T1','upper_dq':0.1,'ee_object':'config_ball_pos_scale_1.0','object_rotation':1.0,'goal_xy':0.2,'filter':'0.1 current + 0.9 previous'}}
