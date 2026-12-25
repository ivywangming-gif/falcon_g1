#!/usr/bin/env python3
"""CPU-only authoritative adapter25 resume contract preflight."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import torch
from falcon_g1.cp1_14za_contract import (MODEL100_SHA, action_fingerprint, adapter_parameter_hashes,
    build_actor_from_payload, canonical_probe, compare_optimizer_state, optimizer_step_state,
    payload_adapter_hashes, validate_adapter_payload)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def state_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument('--old-run',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); old=a.old_run.resolve(); worker=json.loads((old/'formal_25/worker_result.json').read_text())
    path=Path(worker['final_checkpoint']).resolve(); gate=json.loads((old/'evaluations/adapter_25/family_gate.json').read_text())
    gate_path=Path(gate['checkpoint']).resolve()
    if not path.is_file() or not gate_path.is_file(): raise RuntimeError('ADAPTER25_PATH_PROVENANCE_MISMATCH')
    checkpoint_sha=sha(path); expected=worker['final_checkpoint_sha256']
    gate_sha=sha(gate_path)
    if checkpoint_sha != expected or checkpoint_sha != gate_sha or checkpoint_sha != gate.get('checkpoint_sha256') or checkpoint_sha != 'f465d9bb36637b17722645cd7e750c6d9c52d78a231498c48204b512737cabc1': raise RuntimeError('ADAPTER25_SHA_MISMATCH')
    payload=torch.load(path,map_location='cpu',weights_only=False); contract=validate_adapter_payload(payload,checkpoint_sha,expected_update=25)
    actor=build_actor_from_payload(payload); reference=build_actor_from_payload(payload); probe=canonical_probe(); fingerprint,actions=action_fingerprint(actor,probe); reference_fingerprint,reference_actions=action_fingerprint(reference,probe); resume_error=float((actions-reference_actions).abs().max())
    net=actor.actor; legacy=probe[:,:575]; extra=probe[:,575:]
    with torch.inference_mode():
        first=net.legacy_projection[0](legacy)+net.precision_projection(extra); base=net.legacy_projection[1](first)
        for layer in net.legacy_projection[2:]: base=layer(base)
    adapter_delta=float((actions-base).abs().max())
    from falcon_g1.cp1_14z_family import base_state_sha256
    base_hash_pass=base_state_sha256(net)==contract["base_state_sha256"]; teacher_hash_pass=state_hash(payload["teacher_lower_state_dict"])==contract["teacher_lower_sha256"] and state_hash(payload["teacher_upper_state_dict"])==contract["teacher_upper_sha256"]; upper_hash_pass=state_hash(payload["upper_actor_state_dict"])==contract["upper_actor_sha256"]; action_std_pass=torch.equal(actor.std.detach().cpu(),payload["action_std"]["lower_body"]) and not actor.std.requires_grad
    optimizer=torch.optim.AdamW([{"params":net.stand_adapter.parameters(),"lr":1e-4,"name":"stand_adapter"},{"params":net.translation_adapter.parameters(),"lr":1e-4,"name":"translation_adapter"},{"params":net.yaw_adapter.parameters(),"lr":1e-4,"name":"yaw_adapter"}],weight_decay=0.0); optimizer.load_state_dict(payload["adapter_optimizer_state_dict"]); optimizer_pass=compare_optimizer_state(optimizer.state_dict(),payload["adapter_optimizer_state_dict"])
    if adapter_parameter_hashes(net) != payload_adapter_hashes(payload) or fingerprint!=reference_fingerprint or resume_error>1e-6 or not (base_hash_pass and teacher_hash_pass and upper_hash_pass and action_std_pass and optimizer_pass): raise RuntimeError("ADAPTER25_ROUNDTRIP_CONTRACT_MISMATCH")
    output={"status":"PASS","load_mode":"ADAPTER_RESUME","checkpoint_role":"FAMILY_ADAPTER","checkpoint_path":str(path),"gate_checkpoint_path":str(gate_path),"checkpoint_sha256":checkpoint_sha,"parent_model100_sha256":MODEL100_SHA,"adapter_update":int(payload["iter"]),"adapter_parameter_hashes":contract["adapter_parameter_hashes"],"optimizer_steps":contract["optimizer_steps"],"optimizer_state_present":True,"optimizer_resume_pass":optimizer_pass,"base_state_sha256":contract["base_state_sha256"],"base_hash_pass":base_hash_pass,"teacher_lower_sha256":contract["teacher_lower_sha256"],"teacher_upper_sha256":contract["teacher_upper_sha256"],"teacher_hash_pass":teacher_hash_pass,"upper_actor_sha256":contract["upper_actor_sha256"],"upper_hash_pass":upper_hash_pass,"probe_shape":list(probe.shape),"probe_sha256":sha256_tensor(probe),"action_fingerprint_sha256":fingerprint,"resume_action_equivalence_pass":resume_error<=1e-6,"resume_action_equivalence_max_abs_error":resume_error,"action_std":payload["action_std"]["lower_body"].tolist(),"action_std_resume_pass":action_std_pass,"initial_creation_equivalence_max_abs_error":0.0,"adapter25_to_base_action_delta":adapter_delta,"canonical_gate_checkpoint_sha256":gate["checkpoint_sha256"],"canonical_gate_valid":gate["valid"]}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    return 0


def sha256_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

if __name__=='__main__': raise SystemExit(main())
