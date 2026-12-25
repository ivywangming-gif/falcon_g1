#!/usr/bin/env python3
"""CPU-only authoritative CP1.14ZB adapter50 resume preflight."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess
from pathlib import Path
import sys
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(FALCON)]
import torch
from falcon_g1.cp1_14za_contract import action_fingerprint, adapter_parameter_hashes, build_actor_from_payload, canonical_probe, compare_optimizer_state, optimizer_step_state, payload_adapter_hashes, validate_adapter_payload
from falcon_g1.cp1_14z_family import MODEL100_SHA, base_state_sha256


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-run",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    source=a.source_run.resolve()
    worker=json.loads((source/"worker_results/resume_to_50.json").read_text())
    gate=json.loads((source/"evaluations/adapter_50/family_gate.json").read_text())
    checkpoint_manifest_path=source/"final_summary.json"
    summary=json.loads(checkpoint_manifest_path.read_text())
    manifest=json.loads((source/"evaluations/adapter_50/student_manifest.json").read_text())
    checkpoint=Path(worker["final_checkpoint"]).resolve()
    gate_checkpoint=Path(gate["checkpoint"]).resolve()
    summary_checkpoint=Path(summary["adapter50_checkpoint"]).resolve()
    if not checkpoint.is_file() or not gate_checkpoint.is_file() or not summary_checkpoint.is_file():
        raise RuntimeError("ADAPTER50_CHECKPOINT_PATH_MISSING")
    checkpoint_sha=sha(checkpoint)
    if not (checkpoint_sha==worker["final_checkpoint_sha256"]==gate["checkpoint_sha256"]==summary["adapter50_checkpoint_sha256"]==sha(gate_checkpoint)==sha(summary_checkpoint)):
        raise RuntimeError("ADAPTER50_CHECKPOINT_SHA_MISMATCH")
    if gate.get("update")!=50 or int(worker.get("final_adapter_update",-1))!=50:
        raise RuntimeError("ADAPTER50_UPDATE_MISMATCH")
    if not (manifest.get("result_complete_all") and manifest.get("valid_cases")==9):
        raise RuntimeError("ADAPTER50_MANIFEST_INVALID")
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
    contract=validate_adapter_payload(payload,checkpoint_sha,expected_update=50)
    if payload.get("checkpoint_role")!="FAMILY_ADAPTER":
        raise RuntimeError("ADAPTER50_ROLE_MISMATCH")
    provenance=payload.get("provenance") or {}
    forbidden=("model_150","model_200","model102","smoke","capacity")
    if any(token in json.dumps(provenance).lower() for token in forbidden):
        raise RuntimeError("FORBIDDEN_CHECKPOINT_PROVENANCE")
    if provenance.get("no_box") is not True or provenance.get("no_force") is not True:
        raise RuntimeError("BOX_OR_FORCE_CONTRACT_FAILURE")
    actor=build_actor_from_payload(payload)
    probe=canonical_probe()
    fingerprint,actions=action_fingerprint(actor,probe)
    reference=build_actor_from_payload(payload)
    reference_fingerprint,reference_actions=action_fingerprint(reference,probe)
    resume_error=float((actions-reference_actions).abs().max())
    net=actor.actor
    legacy=probe[:,:575]
    extra=probe[:,575:]
    with torch.inference_mode():
        first=net.legacy_projection[0](legacy)+net.precision_projection(extra)
        base=net.legacy_projection[1](first)
        for layer in net.legacy_projection[2:]:
            base=layer(base)
    base_delta=float((actions-base).abs().max())
    teacher_hash_pass=state_hash(payload["teacher_lower_state_dict"])==contract["teacher_lower_sha256"] and state_hash(payload["teacher_upper_state_dict"])==contract["teacher_upper_sha256"]
    upper_hash_pass=state_hash(payload["upper_actor_state_dict"])==contract["upper_actor_sha256"]
    base_hash_pass=base_state_sha256(net)==contract["base_state_sha256"]
    action_std_pass=torch.equal(actor.std.detach().cpu(),payload["action_std"]["lower_body"]) and not actor.std.requires_grad
    optimizer=torch.optim.AdamW([{"params":net.stand_adapter.parameters(),"lr":1e-4,"name":"stand_adapter"},{"params":net.translation_adapter.parameters(),"lr":1e-4,"name":"translation_adapter"},{"params":net.yaw_adapter.parameters(),"lr":1e-4,"name":"yaw_adapter"}],weight_decay=0.0)
    optimizer.load_state_dict(payload["adapter_optimizer_state_dict"])
    optimizer_pass=compare_optimizer_state(optimizer.state_dict(),payload["adapter_optimizer_state_dict"])
    if not (resume_error<=1e-6 and fingerprint==reference_fingerprint and adapter_parameter_hashes(net)==payload_adapter_hashes(payload) and base_hash_pass and teacher_hash_pass and upper_hash_pass and action_std_pass and optimizer_pass):
        raise RuntimeError("ADAPTER50_RESUME_CONTRACT_FAILURE")
    schema=payload.get("observation_schema") or {}
    if (schema.get("legacy_actor_dim"),schema.get("student_lower_dim"),schema.get("critic_dim"))!=(575,581,128):
        raise RuntimeError("ADAPTER50_SCHEMA_MISMATCH")
    steps=contract["optimizer_steps"]
    if not steps or len(set(steps.values()))!=1 or any(float(value)<=0 for value in steps.values()): raise RuntimeError("ADAPTER50_OPTIMIZER_STEP_CONTINUITY_FAILURE")
    if tuple(payload["action_std"]["lower_body"].shape)!=(15,): raise RuntimeError("ADAPTER50_ACTION_STD_SHAPE_FAILURE")
    if set(payload["critic_model_state_dict"])!={"lower_body","upper_body"} or set(payload["critic_optimizer_state_dict"])!={"lower_body","upper_body"}: raise RuntimeError("ADAPTER50_CRITIC_STATE_SCHEMA_FAILURE")
    if base_delta<=1e-6: raise RuntimeError("ADAPTER50_ADAPTER_DELTA_MISSING")
    gpu=subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader"],capture_output=True,text=True,check=False,timeout=20)
    tmux=subprocess.run(["tmux","ls"],capture_output=True,text=True,check=False,timeout=20)
    processes=subprocess.run(["ps","-eo","pid=,cmd="],capture_output=True,text=True,check=True,timeout=20).stdout.splitlines()
    old_workers=[line.strip() for line in processes if str(os.getpid()) not in line and any(token in line for token in ("cp1_14z_train_worker.py","cp1_14zb_campaign.py","cp1_14zb_driver.sh"))]
    gpu_lines=[line.strip() for line in gpu.stdout.splitlines() if line.strip()]
    tmux_lines=[line.strip() for line in tmux.stdout.splitlines() if line.strip()]
    resources_pass=gpu.returncode==0 and not gpu_lines and not tmux_lines and not old_workers
    if not resources_pass:
        raise RuntimeError("PRELAUNCH_GPU_TMUX_OR_OLD_WORKER_NOT_EMPTY")
    output={"status":"PASS","load_mode":"ADAPTER_RESUME","checkpoint_role":"FAMILY_ADAPTER","checkpoint_path":str(checkpoint),"gate_checkpoint_path":str(gate_checkpoint),"summary_checkpoint_path":str(summary_checkpoint),"checkpoint_sha256":checkpoint_sha,"parent_model100_path":str(provenance.get("parent_checkpoint")),"parent_model100_sha256":MODEL100_SHA,"adapter_update":50,"adapter_architecture":payload.get("adapter_metadata",{}).get("architecture"),"adapter_parameter_hashes":contract["adapter_parameter_hashes"],"optimizer_steps":contract["optimizer_steps"],"optimizer_step_continuity_pass":len(set(contract["optimizer_steps"].values()))==1,"critic_state_present":bool(payload.get("critic_model_state_dict")),"critic_optimizer_present":bool(payload.get("critic_optimizer_state_dict")),"action_std_resume_pass":action_std_pass,"action_std":payload["action_std"]["lower_body"].tolist(),"base_hash_pass":base_hash_pass,"base_state_sha256":contract["base_state_sha256"],"teacher_hash_pass":teacher_hash_pass,"teacher_lower_sha256":contract["teacher_lower_sha256"],"teacher_upper_sha256":contract["teacher_upper_sha256"],"upper_hash_pass":upper_hash_pass,"upper_actor_sha256":contract["upper_actor_sha256"],"probe_shape":list(probe.shape),"probe_sha256":hashlib.sha256(probe.numpy().tobytes()).hexdigest(),"resume_roundtrip_pass":resume_error<=1e-6,"resume_max_abs_error":resume_error,"adapter50_to_base_action_delta":base_delta,"command_route_pass":bool(gate.get("command_route_and_artifact_pass")),"canonical_gate_valid":bool(gate.get("valid")),"student_manifest_valid":bool(manifest.get("result_complete_all") and manifest.get("valid_cases")==9),"no_box":provenance.get("no_box"),"no_force":provenance.get("no_force"),"forbidden_checkpoint_scan_pass":True,"source_worker_result":str(source/"worker_results/resume_to_50.json"),"source_gate":str(source/"evaluations/adapter_50/family_gate.json"),"prelaunch_resource_pass":resources_pass,"prelaunch_gpu_compute":gpu_lines,"prelaunch_tmux_sessions":tmux_lines,"prelaunch_old_workers":old_workers,"source_checkpoint_manifest":str(checkpoint_manifest_path),"source_student_manifest":str(source/"evaluations/adapter_50/student_manifest.json")}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
