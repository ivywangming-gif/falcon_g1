from __future__ import annotations
import hashlib, sys
from pathlib import Path
import torch
from torch import nn
REPO=Path(__file__).resolve().parents[1]; FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON'); sys.path[:0]=[str(REPO/'scripts'),str(REPO/'src'),str(FALCON)]
import cp1_13r_bootstrap  # noqa:F401,E402
from falcon_g1.cp1_14_native import CP114NativeLowerNetwork
from falcon_g1.cp1_14z_family import CP114ZFamilyStudentActor,MODEL100,MODEL100_SHA,base_state_sha256,effective_command_from_observation,family_masks,isolated_extra

def teacher(): return nn.Sequential(nn.Linear(575,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,15))
def actor(): return CP114ZFamilyStudentActor(CP114NativeLowerNetwork(teacher()))
def digest(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items(): h.update(k.encode()); h.update(v.detach().numpy().tobytes())
    return h.hexdigest()
def obs(command,n=64):
    torch.manual_seed(14); x=torch.randn(n,581)*.1; x[:,575-115+34]=command[0]; x[:,575-115+35]=command[1]; x[:,575-115+32]=command[2]; return x
def step_changed(command):
    a=actor(); net=a.actor; opt=torch.optim.AdamW([{'params':net.stand_adapter.parameters()},{'params':net.translation_adapter.parameters()},{'params':net.yaw_adapter.parameters()}],lr=1e-4); before={k:digest(v) for k,v in net.adapters().items()}; base=base_state_sha256(net); opt.zero_grad(); net(obs(command)).square().mean().backward(); opt.step(); return {k:digest(v)!=before[k] for k,v in net.adapters().items()},base==base_state_sha256(net)
def test_model100_sha_and_forbidden_parent_names():
    assert hashlib.sha256(MODEL100.read_bytes()).hexdigest()==MODEL100_SHA
    source=(REPO/'src/falcon_g1/cp1_14z_family.py').read_text(); assert all(x in source for x in ('model_102.pt','model_150.pt','model_200.pt','parent must be authorized formal model100'))
def test_zero_init_and_1024_action_equivalence():
    a=actor(); net=a.actor; assert all(torch.count_nonzero(v.weight)==0 for v in net.adapters().values()); x=torch.cat([obs(c,114) for c in ((0,0,0),(.1,0,0),(-.1,0,0),(0,0,.1),(0,0,-.1),(.2,0,0),(-.2,0,0),(0,0,.2),(0,0,-.2))])[:1024]
    with torch.no_grad():
        got=net(x); legacy=x[:,:575]; extra=x[:,575:]; first=net.legacy_projection[0](legacy)+net.precision_projection(extra); expected=net.legacy_projection[1](first)
        for layer in net.legacy_projection[2:]: expected=layer(expected)
    assert torch.equal(got,expected); assert torch.isfinite(got).all()
def test_parent_action_std_restored_and_frozen():
    a=actor(); payload=torch.load(MODEL100,map_location='cpu',weights_only=False); missing,unexpected=a.load_state_dict(payload['student_lower_actor_state_dict'],strict=False); assert set(missing)=={'actor.stand_adapter.weight','actor.translation_adapter.weight','actor.yaw_adapter.weight'} and not unexpected; a.std.requires_grad_(False); assert torch.equal(a.std,payload['action_std']['lower_body']); assert not a.std.requires_grad
def test_masks_and_extra_isolation():
    commands=torch.tensor([[0.,0.,0.],[.1,0,0.],[0,0,.1],[.1,0,.1]]); masks=family_masks(commands); assert masks['stand'].flatten().tolist()==[1,0,0,0]; assert masks['translation'].flatten().tolist()==[0,1,0,1]; assert masks['yaw'].flatten().tolist()==[0,0,1,1]
    extra=torch.arange(12,dtype=torch.float).reshape(2,6); split=isolated_extra(extra); assert torch.count_nonzero(split['translation'][:,5])==0; assert torch.count_nonzero(split['yaw'][:,:5])==0; assert torch.equal(split['yaw'][:,5],extra[:,5])
def test_effective_command_comes_from_verified_actor_observation_slice():
    x=obs((.1,-.2,.3),2); assert torch.equal(effective_command_from_observation(x),torch.tensor([[.1,-.2,.3],[.1,-.2,.3]]))
def test_real_optimizer_step_family_isolation():
    changed,base=step_changed((.1,0,0)); assert changed=={'stand':False,'translation':True,'yaw':False} and base
    changed,base=step_changed((0,0,.1)); assert changed=={'stand':False,'translation':False,'yaw':True} and base
    changed,base=step_changed((0,0,0)); assert changed=={'stand':True,'translation':False,'yaw':False} and base
    changed,base=step_changed((.1,0,.1)); assert changed=={'stand':False,'translation':True,'yaw':True} and base
def test_base_frozen_and_not_adapter_optimizer_member():
    a=actor(); net=a.actor; assert all(not p.requires_grad for p in net.base_parameters()); base_ids={id(p) for p in net.base_parameters()}; adapter_ids={id(p) for p in net.adapter_parameters()}; assert base_ids.isdisjoint(adapter_ids)
def test_checkpoint_and_video_contract_sources():
    policy=(REPO/'src/falcon_g1/cp1_14z_family.py').read_text(); video=(REPO/'scripts/cp1_14z_video_worker.py').read_text(); evaluator=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert all(x in policy for x in ('adapter_state_dict','adapter_optimizer_state_dict','family_contract_version','old checkpoint is parent-only')); assert all(x in video for x in ('VideoWriter','decode_first_frame','mean_pixel','CP114ZVideoIsaacSim')); assert '--family-adapter' in evaluator and 'student_obs_dim' in evaluator
