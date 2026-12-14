# Laboratory Host Requirements

Minimum intended environment:

- 64-bit Ubuntu/Linux with Python 3.10 or newer.
- `python3-venv`, `python3-pip`, `build-essential`, `cmake`, and `git` for the
  optional SDK2 build procedure.
- CPU with AVX2 recommended for ONNX Runtime; no GPU is required for the
  offline checks.
- 8 GB RAM for inference and mock replay; 16 GB is recommended for optional
  MuJoCo rendering.

The package does not require UWB hardware, a G1, DDS, a camera, or a network
connection for `OFFLINE_PACKAGE_PASS`. `pyserial` is used only by the explicit
UWB monitor. The official Unitree SDK2 source is an external, pinned build
input and is not embedded in the archive.

For a clean host with a reviewed package mirror:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip build-essential cmake git
G1_F3_ALLOW_NETWORK_INSTALL=1 ./install.sh
.venv/bin/python tools/self_check.py
.venv/bin/python tools/offline_validation.py
```

For an offline host, install the pinned wheels from the laboratory wheelhouse,
then run `G1_F3_SKIP_INSTALL=1 ./install.sh` followed by the same checks.
