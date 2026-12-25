from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def read(name):
    return (REPO / name).read_text()


def test_cp1_14z_static_contracts():
    module = read("src/falcon_g1/cp1_14z_family.py")
    campaign = read("scripts/cp1_14z_campaign.py")
    driver = read("scripts/cp1_14z_driver.sh")
    video = read("scripts/cp1_14z_video_worker.py")
    assert "MODEL100_SHA" in module and "model_150.pt" in module and "model_200.pt" in module and "model_102.pt" in module
    for token in ("stand_adapter", "translation_adapter", "yaw_adapter", "base_parameters", "action_std_frozen"):
        assert token in module
    for token in ("FAMILY_ISOLATED", "VIDEO_CANARY", "capacity_2048", "capacity_1024_fallback",
                  'f"formal_{update}"', "(500, 750, 1000)", "robot_core_reel_parent_model100.mp4",
                  "robot_core_reel_best.mp4", "CP1_14Z_FAMILY_PROGRESS_V1"):
        assert token in campaign
    assert "--family-adapter" in campaign
    assert "REAL_ISAAC_SIM_RENDER" in campaign and "mp4" in video
    assert "|| true" not in driver and "|| true" not in campaign
    assert "run-root" in driver and "timeout" not in driver
