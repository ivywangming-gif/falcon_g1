import copy
from falcon_g1.cp1_12_baseline_gate import OFFICIAL_SHA256, evaluate_baseline

def row(name, desired=(0,0,0), termination=0):
    metrics={"all_finite":True,"termination_count":termination,"unique_failed_envs":termination,"root_height_min":.72,"torque_saturation_fraction":0.0,"illegal_contact_fraction":0.0,"command_error":.2,"actual_body_twist":{"vx":{"mean":desired[0]},"vy":{"mean":desired[1]},"wz":{"mean":desired[2]}}}
    return {"case":name,"desired":list(desired),"full":copy.deepcopy(metrics),"steady":copy.deepcopy(metrics)}
def fixture(rows):
    return {"schema_version":"CP1_12_BASELINE_V2","status":"PASS","rows":rows,"case_count":len(rows),"official_falcon_sha256":OFFICIAL_SHA256,"official_actor_hash_before":"a","official_actor_hash_after":"a","deterministic":True,"stochastic_sample_count":0,"adapter_initialization":"EXACT_ZERO_FINAL_LAYER","command_harness_max_abs_error":0,"history_contract":"PASS","adapter_hidden_advance_contract":"PASS","partial_reset_contract":"PASS"}
def test_quality_failure_does_not_block_valid_safe_baseline():
    rows=[row("stand"),row("yaw_neg_0.2",(0,0,-.2))]; rows[1]["steady"]["actual_body_twist"]["wz"]["mean"]=.1
    result=evaluate_baseline(fixture(rows),{"status":"COMPLETE","worker_return_code":0},["stand","yaw_neg_0.2"])
    assert result["BASELINE_VALIDITY_PASS"]=="YES" and result["BASELINE_SAFETY_PASS"]=="YES"
    assert result["BASELINE_QUALITY_PASS"]=="NO" and result["TRAINING_RESTART_ELIGIBLE"]=="YES"
def test_missing_schema_blocks_training():
    report=fixture([row("stand")]); report.pop("schema_version")
    assert evaluate_baseline(report,{"status":"COMPLETE","worker_return_code":0},["stand"])["BASELINE_VALIDITY_PASS"]=="NO"
def test_stand_physical_failure_blocks_training():
    report=fixture([row("stand",termination=1)])
    result=evaluate_baseline(report,{"status":"COMPLETE","worker_return_code":0},["stand"])
    assert result["BASELINE_SAFETY_PASS"]=="NO" and result["TRAINING_RESTART_ELIGIBLE"]=="NO"
def test_high_speed_quality_or_failure_is_nonblocking():
    rows=[row("stand"),row("vx_pos_0.5",(.5,0,0),termination=1)]
    result=evaluate_baseline(fixture(rows),{"status":"COMPLETE","worker_return_code":0},["stand","vx_pos_0.5"])
    assert result["TRAINING_RESTART_ELIGIBLE"]=="YES"
