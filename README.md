# DAVE Multibeam Sonar GPU Backends

DAVE's multibeam sonar plugin uses CUDA, cuBLAS and cuFFT for its sonar calculations, which limits it to NVIDIA GPUs.

The idea behind this project is to remove that dependency by implementing the same sonar compute pipeline using wgpu and SYCL, while keeping the original CUDA implementation available. The backend can be selected at build time without changing how the rest of the simulator works.

This is based on DAVE running on ROS 2 Jazzy and Gazebo Harmonic.

## Backends

| Backend | Implementation | Directory |
|---|---|---|
| WGPU | Rust, wgpu and WGSL | `sonar_wgpu/` |
| SYCL | C++ with AdaptiveCpp / DPC++ | `sonar_sycl/` |
| CUDA | Original CUDA, cuBLAS and cuFFT implementation | `gazebo/dave_gz_multibeam_sonar/multibeam_sonar/` |

The backend is selected using the `MULTIBEAM_BACKEND` CMake option.

## Implementation

### WGPU

The sonar calculations are implemented as WGSL compute shaders, with Rust handling GPU buffer allocation and compute dispatch through wgpu.

The main parts of the pipeline are:

- `scatter_sum_fused.wgsl`: scatter-sum of beam footprint energy.
- `matmul_dual.wgsl`: matrix multiplication for beam projection and summation.
- `fft_twiddle.wgsl`, `bluestein_prepare.wgsl`, `pointwise_mul.wgsl` and `bluestein_finalize.wgsl`: arbitrary-length forward DFT using Bluestein's algorithm (`prepare -> fft_fwd -> pointwise_mul -> fft_inv -> finalize`).

One reason for using Bluestein's algorithm is that the sonar pipeline needs to handle FFT sizes that are not necessarily powers of two.

The Rust library exposes a C interface through `include/sonar_wgpu.h`, so the existing C++ sonar plugin can call it without having to deal with Rust directly.

The interface provides four functions:

- `sonar_wgpu_create`
- `sonar_wgpu_destroy`
- `sonar_wgpu_run`
- `sonar_wgpu_run_profiled`

The noise generated for each frame is seeded using `frame_seed`. There are also stage-level profiling tests and Criterion benchmarks for measuring the compute pipeline.

### SYCL

The SYCL implementation follows the original CUDA pipeline more closely.

Instead of calling cuBLAS for matrix multiplication, it uses a tiled matrix multiplication kernel. The cuFFT calls are replaced with a Bluestein FFT implementation.

The C interface in `include/sonar_sycl.h` follows the same structure as the WGPU interface so that both backends can be called from the C++ plugin in a similar way.

A microbenchmark is available in `sonar_sycl/bench/bench_sycl.cpp`.

### Integration with DAVE

The changes to the existing sonar plugin are mainly in `gazebo/dave_gz_multibeam_sonar/`.

The `sonar_calculation_wgpu` and `sonar_calculation_sycl` wrappers pass the sonar configuration and ping data from the C++ plugin to the respective backend through its C interface.

`MultibeamSonarSensor.cc` selects the implementation using `DAVE_USE_WGPU` or `DAVE_USE_SYCL` at compile time. The original CUDA path is still available.

## Building

### Requirements

- ROS 2 Jazzy
- Gazebo Harmonic
- Rust and Cargo for the WGPU backend
- A supported GPU driver with Vulkan support for the WGPU setup below
- AdaptiveCpp or DPC++ for the SYCL backend
- CMake and colcon

### 1. Clone the repository

```sh
git clone https://github.com/BhuvanB404/Dave-cuda-to-agnostic-port.git
cd Dave-cuda-to-agnostic-port
```

### 2. Build the WGPU library

```sh
cd sonar_wgpu
cargo build --release
cd ..
```

This builds the shared library that the C++ sonar plugin links against.

```text
sonar_wgpu/target/release/libsonar_wgpu.so
```

### 3. Build the ROS packages

Source the ROS environment:

```sh
source /opt/ros/jazzy/setup.bash
```

From the ROS workspace root, build the sonar packages (`SONAR_WGPU_ROOT` defaults to `sonar_wgpu/` relative to `multibeam_sonar/CMakeLists.txt`, or can be overridden explicitly):

```sh
colcon build --symlink-install \
    --packages-select multibeam_sonar multibeam_sonar_system \
    --cmake-clean-cache \
    --cmake-args \
        -DMULTIBEAM_BACKEND=WGPU \
        -DSONAR_WGPU_ROOT=/path/to/Dave-cuda-to-agnostic-port/sonar_wgpu
```

This assumes the DAVE packages and their dependencies are already available in the ROS workspace.

### Building with SYCL

First build and test the SYCL compute library with a SYCL compiler (Intel oneAPI `icpx` or AdaptiveCpp `acpp`):

```sh
cd sonar_sycl
cmake -B build -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
cd ..
```

Then select the SYCL backend in `colcon build` (`SONAR_SYCL_ROOT` defaults to `sonar_sycl/` relative to `multibeam_sonar/CMakeLists.txt`):

```sh
colcon build --symlink-install \
    --packages-select multibeam_sonar multibeam_sonar_system \
    --cmake-clean-cache \
    --cmake-args \
        -DMULTIBEAM_BACKEND=SYCL \
        -DSONAR_SYCL_ROOT=/path/to/Dave-cuda-to-agnostic-port/sonar_sycl
```

### Building with CUDA

To use the original implementation:

```sh
colcon build --symlink-install \
    --packages-select multibeam_sonar multibeam_sonar_system \
    --cmake-clean-cache \
    --cmake-args \
        -DMULTIBEAM_BACKEND=CUDA
```

## Running the simulator

After building the WGPU backend, source the workspace and select Vulkan:

```sh
source install/setup.bash
export SONAR_WGPU_BACKENDS=vulkan
```

Launch the multibeam sonar example world:

```sh
ros2 launch dave_demos dave_sensor.launch.py \
    namespace:=blueview_p900 \
    world_name:=dave_multibeam_sonar \
    paused:=false \
    gui:=false \
    headless:=true \
    x:=0 y:=0 z:=2.0
```

The sonar output is written to CSV files in the working directory:

```text
SonarRawData_*.csv
SonarRawData_beam_angles.csv
```

## Testing and benchmarks

Both backends include standalone numerical tests that compare the full GPU pipeline (scatter, beam-pattern correction, and Bluestein forward DFT) against an independent CPU direct-DFT reference across power-of-two and non-power-of-two frequency counts (including `n_freq=399` for BlueView P900).

Run the WGPU tests, stage profiler, and Criterion benchmarks:

```sh
cd sonar_wgpu
cargo test --release
SONAR_WGPU_ENABLE_TIMESTAMPS=1 cargo test --release --test profile_stages -- --nocapture
cargo bench
```

Run the SYCL numerical tests and microbenchmark:

```sh
cd sonar_sycl
ctest --test-dir build --output-on-failure
./build/sonar_sycl_bench
```

A 30-second Gazebo world-run capture for the WGPU backend (launch log, output summary, and range-profile plot) is archived in `docs/`. That recorded simulator run is for the WGPU backend on a single GPU and does not establish cross-vendor parity across all GPUs.

## Repository layout

```text
.
├── sonar_wgpu/       # Rust and WGSL compute backend
├── sonar_sycl/       # C++ SYCL compute backend
├── gazebo/           # DAVE sonar plugin and backend integration
├── dave/             # DAVE simulator packages
├── dave_interfaces/  # ROS interfaces
├── examples/         # Example worlds and launch files
├── models/           # Simulation models
└── docs/             # World-run verification results
```

## License

Apache-2.0, following the original DAVE project. Both the WGPU and SYCL backend implementations use the same license.
