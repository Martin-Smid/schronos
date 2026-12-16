# Installation

An **NVIDIA GPU is required** (the solvers run on CuPy).

## Prerequisites

### NVIDIA driver

Run `nvidia-smi` to check that your GPU is listed. In WSL 2, install the driver on Windows only.

### CUDA Toolkit

Check the installed version:

```bash
nvcc --version
```

If the toolkit is missing, install CUDA Toolkit 12.x. SCHRONOS has been tested with 12.6. CUDA 13 is untested.

**Windows** — [Download CUDA Toolkit 12.6 from NVIDIA](https://developer.nvidia.com/cuda-12-6-3-download-archive) and select Windows.

**Linux (APT)** — For CUDA 12.6, [enable NVIDIA’s CUDA repository](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-installation-guide-linux/index.html) for your distribution, then run:

```bash
sudo apt update && sudo apt install cuda-toolkit-12-6
```

If your distribution already provides CUDA 12.x, you can use `sudo apt update && sudo apt install nvidia-cuda-toolkit` instead.

After installation, open a new terminal and check again:

```bash
nvcc --version
```

### Python

Python 3.11 or newer (tested with 3.11 and 3.12).

## Install

```bash
git clone https://github.com/Martin-Smid/schronos.git
cd schronos
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -e ".[cuda12,test]"        # dependencies + the cupy-cuda12x wheel (".[cuda11]" for CUDA 11)
```

Check that CuPy finds CUDA:

```bash
python -c "import cupy; print(cupy.__version__, cupy.cuda.runtime.runtimeGetVersion(), cupy.arange(4).sum().item())"
```

The last value should be `6`. From the repository root, run one small GPU check:

```bash
python tests/other/test_diagnostics_kinetic_parseval.py
```

Look for `PASS`. The [full regression and validation suites](validation/index.md) take longer.

## First run

See the [User guide](user_guide.md) (building blocks, output files, restarting runs) and `examples/README.md` in the repository; for instance
`python -m examples.initialize_simulation` runs a small soliton simulation. Output goes to `schronos_output/` (git-ignored, can become very large).
A run without gravity and astrophysical units (oscillator, optics) is described in [Units-free mode](units_free_mode.md).

