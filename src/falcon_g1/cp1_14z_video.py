"""Isaac Lab simulator subclass that owns a real RGB camera for CP1.14Z reels."""
from omni.isaac.lab.sensors import Camera, CameraCfg
from omni.isaac.lab import sim as sim_utils
from humanoidverse.simulator.isaacsim.isaacsim import IsaacSim

class CP114ZVideoIsaacSim(IsaacSim):
    def _setup_scene(self):
        super()._setup_scene()
        self.cp114z_camera = Camera(CameraCfg(
            prim_path="/World/CP114ZReviewCamera", update_period=0.0,
            height=360, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=4.0,
                horizontal_aperture=20.955, clipping_range=(0.1, 30.0),
            ),
        ))
