from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'scripts'))
from cp1_14x_metrics import METRIC_SEMANTICS_VERSION, action_delta_metrics, compute_per_env_metrics

def sample(steps=4,envs=4):
 a=np.zeros((steps,envs,3)); c=np.zeros_like(a); return a,c

def test_metric_version(): assert METRIC_SEMANTICS_VERSION=='CP1.14X_PER_ENV_METRICS_V2'
def test_four_env_integrals_remain_separate():
 a,c=sample(); a[:,:,0]=np.arange(1,5); m=compute_per_env_metrics(a,c,control_dt=.5,steady_start_s=0,requested_command=(0,0,0)); assert m['integrated_actual_per_env']==[[2,0,0],[4,0,0],[6,0,0],[8,0,0]]
def test_positive_negative_envs_do_not_cancel():
 a,c=sample(); a[:,0,0]=1; a[:,1,0]=-1; m=compute_per_env_metrics(a,c,control_dt=.25,steady_start_s=0,requested_command=(0,0,0)); assert m['integrated_actual_per_env'][0][0]==1 and m['integrated_actual_per_env'][1][0]==-1
def test_steady_start_seconds_converts_to_steps():
 a,c=sample(100); m=compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=1,requested_command=(0,0,0)); assert m['steady_start_step']==50 and m['steady_steps']==50
def test_empty_steady_interval_rejected():
 a,c=sample();
 with pytest.raises(ValueError): compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=1,requested_command=(0,0,0))
def test_shape_contract():
 with pytest.raises(ValueError): compute_per_env_metrics(np.zeros((4,3)),np.zeros((4,3)),control_dt=.02,steady_start_s=0,requested_command=(0,0,0))
def test_wrong_sign_zero_counts_as_wrong():
 a,c=sample(); c[:,:,0]=.1; m=compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=0,requested_command=(.1,0,0)); assert m['wrong_sign_fraction_per_env']==[1,1,1,1]
def test_axis_utilization_per_env():
 a,c=sample(); c[:,:,2]=.2; a[:,:,2]=.1; m=compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=0,requested_command=(0,0,.2)); assert m['command_axis_utilization_per_env']==[.5]*4
def test_raw_four_env_arrays_present():
 a,c=sample(); m=compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=0,requested_command=(0,0,0)); assert len(m['actual_mean_per_env'])==len(m['command_error_rmse_per_env'])==4
def test_aggregates_include_raw_median_p90():
 a,c=sample(); m=compute_per_env_metrics(a,c,control_dt=.02,steady_start_s=0,requested_command=(0,0,0)); assert {'raw','mean','median','min','max','p90','max_abs'}<=m['translation_drift_per_env_aggregate'].keys()
def test_lower_delta_is_not_diluted_by_upper():
 lower=np.ones((2,4,15)); x=action_delta_metrics(lower,'lower'); assert x['lower_action_delta_mean']==1 and len(x['lower_action_delta_per_joint_mean'])==15
def test_upper_delta_separate():
 upper=np.zeros((2,4,14)); x=action_delta_metrics(upper,'upper'); assert x['upper_action_delta_max']==0 and len(x['upper_action_delta_per_joint_p99'])==14
def test_evaluator_reads_runtime_dt():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert 'simulation_dt=float(env.sim_dt)' in s and 'control_dt=float(env.dt)' in s
def test_old_integrated_field_not_reused():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert '"integrated_x_y_yaw":' not in s and 'integrated_x_y_yaw_legacy_concat_sum' in s
def test_teacher_student_share_metric_implementation():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert s.count('compute_per_env_metrics(')==1
def test_actor_dimensions_explicit():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert '"student_obs_dim":581' in s and '"teacher_obs_dim":575' in s and '"upper_obs_dim":575' in s
def test_lower_and_upper_delta_not_concatenated():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert 'torch.cat((lower-teacher_lower,upper-teacher_upper)' not in s
def test_canary_separate_from_formal_outputs():
 s=(REPO/'scripts/cp1_14x_driver.sh').read_text(); assert '$RUN_ROOT/canary/teacher' in s and '$RUN_ROOT/teacher/$case_name.json' in s
def test_pair_id_seed_and_config_passed_to_both():
 s=(REPO/'scripts/cp1_14x_driver.sh').read_text(); assert '--pair-id "$pair_id"' in s and '--seed 35' in s and '--config-sha "$CONFIG_SHA"' in s
def test_manifest_requires_v2_fields():
 s=(REPO/'scripts/cp1_14x_manifest.py').read_text(); assert 'integrated_actual_per_env' in s and 'metric_semantics_version' in s
def test_non_timeout_fields_are_distinct():
 s=(REPO/'scripts/cp1_14_case_eval.py').read_text(); assert all(x in s for x in ('root_height_terminations','orientation_terminations','illegal_contact_terminations','other_terminations'))
def test_legacy_gate_thresholds_unchanged():
 s=(REPO/'scripts/cp1_14x_compare.py').read_text(); assert "median_core_error_improvement_ge_15" in s and '>=0.15' in s and 'action_delta_p99_le_025' in s and '<=.25' in s
def test_legacy_gate_marks_legacy_drift(): assert 'LEGACY_GATE_USES_LEGACY_DRIFT' in (REPO/'scripts/cp1_14x_compare.py').read_text()
def test_v2_report_does_not_authorize():
 s=(REPO/'scripts/cp1_14x_compare.py').read_text(); assert "'automatic_authorization':False" in s and "'training_authorized':False" in s
def test_driver_has_no_unrecorded_or_true(): assert '|| true' not in (REPO/'scripts/cp1_14x_driver.sh').read_text()
def test_student_checkpoint_sha_frozen(): assert 'c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5' in (REPO/'scripts/cp1_14x_driver.sh').read_text()
def test_driver_exports_pythonpath_before_heartbeat():
 s=(REPO/'scripts/cp1_14x_driver.sh').read_text(); assert s.index('export PYTHONPATH') < s.index('heartbeat &')
