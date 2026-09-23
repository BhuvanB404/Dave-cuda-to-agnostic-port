# Vendor-Neutral GPU Backends for the DAVE Multibeam Sonar Simulator

Replaces the CUDA-only compute path of DAVE's multibeam sonar plugin
(ROS 2 Jazzy, Gazebo Harmonic) with pluggable, vendor-neutral GPU
compute backends:

| Backend | Library | Stack |
|---|---|---|
| `WGPU` | [`sonar_wgpu/`](sonar_wgpu) | Rust + wgpu, WGSL compute shaders |
| `SYCL` | [`sonar_sycl/`](sonar_sycl) | C++ SYCL (AdaptiveCpp / DPC++) |
| `CUDA` | (original upstream path) | CUDA + cuBLAS + cuFFT |

The backend is selected at build time with
`-DMULTIBEAM_BACKEND={CUDA,WGPU,SYCL}`.

## What changed vs. upstream DAVE

- `gazebo/dave_gz_multibeam_sonar/multibeam_sonar/sonar_calculation_wgpu.{hh,cc}`
  and `sonar_calculation_sycl.{hh,cc}`: plugin-side wrappers that marshal
  beam/sonar configuration and ping data to the backend's C ABI.
- `MultibeamSonarSensor.cc`: compile-time backend switch (`DAVE_USE_WGPU`,
  `DAVE_USE_SYCL`) alongside the original CUDA path.
- `CMakeLists.txt`: `MULTIBEAM_BACKEND` option; WGPU mode links
  `libsonar_wgpu.so` from the Rust release build.

## sonar_wgpu (Rust / wgpu / WGSL)

The full sonar compute pipeline implemented as WGSL compute shaders:

- `scatter_sum_fused.wgsl` — fused scatter-sum of beam footprint energy
- `matmul_dual.wgsl` — dual matrix-multiply (beam projection/sum)
- Bluestein FFT: `fft_twiddle.wgsl`, `bluestein_prepare.wgsl`,
  `bluestein_finalize.wgsl` — arbitrary-size DFT including the
  non-power-of-two sizes DAVE's beam layouts need
- `pointwise_mul.wgsl`

The crate exposes a minimal C ABI (`include/sonar_wgpu.h`) —
`sonar_wgpu_create/destroy/run/run_profiled` — so the C++ plugin has no
Rust build dependency. Per-frame noise is seeded via `frame_seed`.

## sonar_sycl (C++ / SYCL)

Mirrors the CUDA pipeline one-to-one while removing NVIDIA-only
dependencies: a tiled matrix-multiply kernel replaces cuBLAS, and a
Bluestein FFT replaces cuFFT. C ABI (`include/sonar_sycl.h`) shaped like
the WGPU one so the plugin wrapper stays symmetric. Includes a
micro-benchmark harness (`bench/bench_sycl.cpp`).

## Building

### 1. Build the Rust WGPU library

```bash
cd sonar_wgpu
cargo build --release
```

### 2. Build the sonar packages with the chosen backend

```bash
source /opt/ros/jazzy/setup.bash
cd <workspace root>
colcon build --symlink-install \
  --packages-select multibeam_sonar multibeam_sonar_system \
  --cmake-clean-cache \
  --cmake-args \
    -DMULTIBEAM_BACKEND=WGPU \
    -DSONAR_WGPU_ROOT="$PWD/../sonar_wgpu"
```

Use `-DMULTIBEAM_BACKEND=SYCL -DSONAR_SYCL_ROOT=...` for the SYCL
backend, or `CUDA` for the original path.

### 3. Run the example world

```bash
source install/setup.bash
export SONAR_WGPU_BACKENDS=vulkan
ros2 launch dave_demos dave_sensor.launch.py \
  namespace:=blueview_p900 \
  world_name:=dave_multibeam_sonar \
  paused:=false gui:=true headless:=true \
  x:=0 y:=0 z:=2.0
```

Sonar output (`SonarRawData_*.csv`, `SonarRawData_beam_angles.csv`) is
written to the working directory. A verified 30 s run is recorded under
[`docs/`](docs) (launch log, quality summary, range-profile plot).

## License

DAVE upstream code is Apache-2.0 (see `LICENSE`). Backend additions in
`sonar_wgpu/` and `sonar_sycl/` follow the same license.
