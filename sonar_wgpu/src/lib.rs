//! sonar_wgpu: vendor-agnostic GPU compute backend for DAVE multibeam sonar.
//!
//! Pipeline (single command encoder):
//! 1. Fused ray scatter + beam sum (`scatter_sum_fused.wgsl`)
//! 2. Beam pattern correction matmul (`matmul_dual.wgsl`)
//! 3. Bluestein arbitrary-length forward DFT (`bluestein_prepare` -> `fft_fwd`
//!    -> `pointwise_mul` -> `fft_inv` -> `bluestein_finalize`)

use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::str::FromStr;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const SCATTER_SUM_FUSED_WGSL: &str = include_str!("shaders/scatter_sum_fused.wgsl");
const MATMUL_DUAL_WGSL: &str = include_str!("shaders/matmul_dual.wgsl");
const FFT_TWIDDLE_WGSL: &str = include_str!("shaders/fft_twiddle.wgsl");
const BLUESTEIN_PREPARE_WGSL: &str = include_str!("shaders/bluestein_prepare.wgsl");
const BLUESTEIN_FINALIZE_WGSL: &str = include_str!("shaders/bluestein_finalize.wgsl");
const POINTWISE_MUL_WGSL: &str = include_str!("shaders/pointwise_mul.wgsl");

const MAX_FFT_M: usize = 1024; // Matches sh_re/sh_im workgroup array size in fft_twiddle.wgsl.
const NUM_TIMESTAMP_PASSES: u32 = 7;
const NUM_TIMESTAMP_QUERIES: u32 = NUM_TIMESTAMP_PASSES * 2;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[allow(non_snake_case)]
struct ScatterConfig {
    nBeams: u32,
    nRays: u32,
    nFreq: u32,
    raySkips: u32,
    soundSpeed: f32,
    delta_f: f32,
    sourceTerm: f32,
    attenuation: f32,
    areaScaler: f32,
    maxDistance: f32,
    frameSeed: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MatConfig {
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[allow(non_snake_case)]
struct FftTwConfig {
    n: u32,
    nBeams: u32,
    inverse: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[allow(non_snake_case)]
struct PrepareConfig {
    nBeams: u32,
    nFreq: u32,
    m: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
#[allow(non_snake_case)]
struct FinalizeConfig {
    nBeams: u32,
    nFreq: u32,
    m: u32,
    delta_f: f32,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MulConfig {
    n: u32,
    m: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Default, Debug)]
pub struct SonarWgpuRunTimings {
    pub upload_us: u64,
    pub scatter_us: u64,
    pub beam_sum_us: u64,
    pub readback_us: u64,
    pub fallback_scatter_sum_us: u64,
    pub correction_us: u64,
    pub dft_us: u64,
    pub total_us: u64,
}

struct PipelineObj {
    pipeline: wgpu::ComputePipeline,
}

impl PipelineObj {
    fn new(device: &wgpu::Device, src: &str, label: &str) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline }
    }

    fn bind_group(&self, device: &wgpu::Device, entries: &[wgpu::BindGroupEntry]) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries,
        })
    }
}

pub struct SonarWgpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,

    scatter_sum_fused_pl: PipelineObj,
    matmul_dual_pl: PipelineObj,
    fft_twiddle_pl: PipelineObj,
    bluestein_prepare_pl: PipelineObj,
    bluestein_finalize_pl: PipelineObj,
    pointwise_mul_pl: PipelineObj,

    depth_buf: wgpu::Buffer,
    normals_buf: wgpu::Buffer,
    reflect_buf: wgpu::Buffer,
    beam_corrector_buf: wgpu::Buffer,

    beam_re_buf: wgpu::Buffer,
    beam_im_buf: wgpu::Buffer,
    _cor_re_buf: wgpu::Buffer,
    _cor_im_buf: wgpu::Buffer,

    _chirp_conj_re_buf: wgpu::Buffer,
    _chirp_conj_im_buf: wgpu::Buffer,
    _chirp_fft_re_buf: wgpu::Buffer,
    _chirp_fft_im_buf: wgpu::Buffer,
    _twiddle_re_buf: wgpu::Buffer,
    _twiddle_im_buf: wgpu::Buffer,
    _a_re_buf: wgpu::Buffer,
    _a_im_buf: wgpu::Buffer,

    staging_buf: wgpu::Buffer,

    scatter_cfg_buf: wgpu::Buffer,
    _mat_cfg_buf: wgpu::Buffer,
    _fft_fwd_cfg_buf: wgpu::Buffer,
    _fft_inv_cfg_buf: wgpu::Buffer,
    _prepare_cfg_buf: wgpu::Buffer,
    finalize_cfg_buf: wgpu::Buffer,
    _mul_cfg_buf: wgpu::Buffer,

    scatter_sum_bg: wgpu::BindGroup,
    matmul_dual_bg: wgpu::BindGroup,
    prepare_bg: wgpu::BindGroup,
    fft_fwd_a_bg: wgpu::BindGroup,
    pointwise_mul_bg: wgpu::BindGroup,
    fft_inv_a_bg: wgpu::BindGroup,
    finalize_bg: wgpu::BindGroup,

    n_beams: usize,
    n_rays: usize,
    n_freq: usize,
    ray_skips: usize,
    fft_m: usize,

    bc_scratch: Vec<f32>,

    query_set: Option<wgpu::QuerySet>,
    query_resolve_buf: Option<wgpu::Buffer>,
    query_staging_buf: Option<wgpu::Buffer>,
    timestamp_period: f32,
}

pub type SonarWgpu = SonarWgpuContext;

fn parse_backends_from_env() -> wgpu::Backends {
    let Ok(raw) = std::env::var("SONAR_WGPU_BACKENDS") else {
        return wgpu::Backends::VULKAN;
    };
    let mut out = wgpu::Backends::empty();
    for token in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        match token.as_str() {
            "vulkan" => out |= wgpu::Backends::VULKAN,
            "metal" => out |= wgpu::Backends::METAL,
            "dx12" => out |= wgpu::Backends::DX12,
            "gl" | "gles" | "opengl" => out |= wgpu::Backends::GL,
            "browser" => out |= wgpu::Backends::BROWSER_WEBGPU,
            "primary" => out |= wgpu::Backends::PRIMARY,
            "secondary" => out |= wgpu::Backends::SECONDARY,
            _ => {}
        }
    }
    if out.is_empty() {
        wgpu::Backends::VULKAN
    } else {
        out
    }
}

fn env_truthy(var: &str, default: bool) -> bool {
    match std::env::var(var) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | ""),
        Err(_) => default,
    }
}

fn select_adapter(instance: &wgpu::Instance, backends: wgpu::Backends) -> Option<wgpu::Adapter> {
    let name_filter = std::env::var("SONAR_WGPU_ADAPTER_NAME").ok();
    let prefer_nvidia = env_truthy("SONAR_WGPU_PREFER_NVIDIA", false);
    if name_filter.is_none() && !prefer_nvidia {
        return None;
    }

    let mut adapters: Vec<wgpu::Adapter> = instance.enumerate_adapters(backends);
    if adapters.is_empty() {
        return None;
    }

    if let Some(filter) = name_filter {
        let needle = filter.to_ascii_lowercase();
        if let Some(idx) = adapters
            .iter()
            .position(|a| a.get_info().name.to_ascii_lowercase().contains(&needle))
        {
            return Some(adapters.remove(idx));
        }
    }
    if prefer_nvidia {
        if let Some(idx) = adapters.iter().position(|a| {
            let info = a.get_info();
            info.vendor == 0x10de || info.name.to_ascii_lowercase().contains("nvidia")
        }) {
            return Some(adapters.remove(idx));
        }
    }
    None
}

fn parse_u64_env(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| u64::from_str(v.trim()).ok())
        .unwrap_or(default)
}

fn duration_us(d: Duration) -> u64 {
    d.as_micros() as u64
}

fn next_power_of_2(n: usize) -> usize {
    let mut p = 1;
    while p < n {
        p *= 2;
    }
    p
}

fn make_twiddle(n: usize) -> (Vec<f32>, Vec<f32>) {
    let half = n / 2;
    let mut re = vec![0.0f32; half];
    let mut im = vec![0.0f32; half];
    for k in 0..half {
        let angle = -2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
        re[k] = angle.cos() as f32;
        im[k] = angle.sin() as f32;
    }
    (re, im)
}

impl SonarWgpuContext {
    pub fn new(
        n_beams: usize,
        n_rays: usize,
        n_freq: usize,
        ray_skips: usize,
    ) -> Result<Self, String> {
        pollster::block_on(Self::new_async(n_beams, n_rays, n_freq, ray_skips))
    }

    pub fn timestamps_enabled(&self) -> bool {
        self.query_set.is_some()
    }

    async fn new_async(
        n_beams: usize,
        n_rays: usize,
        n_freq: usize,
        ray_skips: usize,
    ) -> Result<Self, String> {
        if n_beams == 0 || n_rays == 0 || n_freq == 0 {
            return Err("Dimensions must be > 0".to_string());
        }
        if ray_skips == 0 {
            return Err("ray_skips must be > 0".to_string());
        }
        if n_rays < ray_skips {
            return Err("n_rays must be >= ray_skips".to_string());
        }

        let fft_m = next_power_of_2(2 * n_freq - 1).max(2);
        if fft_m > MAX_FFT_M {
            return Err(format!(
                "fft_m={fft_m} exceeds workgroup shared memory limit {MAX_FFT_M} (max n_freq={})",
                MAX_FFT_M / 2
            ));
        }

        let backends = parse_backends_from_env();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter = if let Some(a) = select_adapter(&instance, backends) {
            a
        } else {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .ok_or("No GPU adapter found")?
        };

        let info = adapter.get_info();
        eprintln!(
            "[sonar_wgpu] Adapter: {} ({:?}, vendor=0x{:04x})",
            info.name, info.backend, info.vendor
        );

        let adapter_features = adapter.features();
        let supports_timestamps = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && env_truthy("SONAR_WGPU_ENABLE_TIMESTAMPS", false);
        let mut required_features = wgpu::Features::empty();
        if supports_timestamps {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features,
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                },
                None,
            )
            .await
            .map_err(|e| format!("request_device failed: {e}"))?;

        macro_rules! sbuf {
            ($n:expr, $name:expr) => {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some($name),
                    size: ($n * size_of::<f32>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            };
        }
        macro_rules! ubuf {
            ($t:ty, $name:expr) => {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some($name),
                    size: size_of::<$t>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
        }

        let total_rays = n_rays * n_beams;
        let beam_total = n_beams * n_freq;

        let depth_buf = sbuf!(total_rays, "depth");
        let normals_buf = sbuf!(total_rays * 3, "normals");
        let reflect_buf = sbuf!(total_rays, "reflectivity");
        let beam_corrector_buf = sbuf!(n_beams * n_beams, "beam_corrector");
        let beam_re_buf = sbuf!(beam_total, "beam_re");
        let beam_im_buf = sbuf!(beam_total, "beam_im");
        let cor_re_buf = sbuf!(beam_total, "cor_re");
        let cor_im_buf = sbuf!(beam_total, "cor_im");

        let chirp_conj_re_buf = sbuf!(n_freq, "chirp_conj_re");
        let chirp_conj_im_buf = sbuf!(n_freq, "chirp_conj_im");
        let chirp_fft_re_buf = sbuf!(fft_m, "chirp_fft_re");
        let chirp_fft_im_buf = sbuf!(fft_m, "chirp_fft_im");
        let twiddle_re_buf = sbuf!(fft_m / 2, "twiddle_re");
        let twiddle_im_buf = sbuf!(fft_m / 2, "twiddle_im");
        let a_re_buf = sbuf!(n_beams * fft_m, "a_re");
        let a_im_buf = sbuf!(n_beams * fft_m, "a_im");

        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: (beam_total * 2 * size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let scatter_cfg_buf = ubuf!(ScatterConfig, "scatter_cfg");
        let mat_cfg_buf = ubuf!(MatConfig, "mat_cfg");
        let fft_fwd_cfg_buf = ubuf!(FftTwConfig, "fft_fwd_cfg");
        let fft_inv_cfg_buf = ubuf!(FftTwConfig, "fft_inv_cfg");
        let prepare_cfg_buf = ubuf!(PrepareConfig, "prepare_cfg");
        let finalize_cfg_buf = ubuf!(FinalizeConfig, "finalize_cfg");
        let mul_cfg_buf = ubuf!(MulConfig, "mul_cfg");

        let scatter_sum_fused_pl =
            PipelineObj::new(&device, SCATTER_SUM_FUSED_WGSL, "scatter_sum_fused");
        let matmul_dual_pl = PipelineObj::new(&device, MATMUL_DUAL_WGSL, "matmul_dual");
        let fft_twiddle_pl = PipelineObj::new(&device, FFT_TWIDDLE_WGSL, "fft_twiddle");
        let bluestein_prepare_pl =
            PipelineObj::new(&device, BLUESTEIN_PREPARE_WGSL, "bluestein_prepare");
        let bluestein_finalize_pl =
            PipelineObj::new(&device, BLUESTEIN_FINALIZE_WGSL, "bluestein_finalize");
        let pointwise_mul_pl = PipelineObj::new(&device, POINTWISE_MUL_WGSL, "pointwise_mul");

        let scatter_sum_bg = scatter_sum_fused_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: depth_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: normals_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: reflect_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: beam_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: beam_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: scatter_cfg_buf.as_entire_binding() },
            ],
        );

        let matmul_dual_bg = matmul_dual_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: beam_corrector_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: beam_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: beam_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cor_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: cor_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mat_cfg_buf.as_entire_binding() },
            ],
        );

        let prepare_bg = bluestein_prepare_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: cor_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: cor_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: chirp_conj_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: chirp_conj_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: a_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: a_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: prepare_cfg_buf.as_entire_binding() },
            ],
        );

        let fft_fwd_a_bg = fft_twiddle_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: a_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: twiddle_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: twiddle_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: fft_fwd_cfg_buf.as_entire_binding() },
            ],
        );

        let pointwise_mul_bg = pointwise_mul_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: a_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: chirp_fft_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: chirp_fft_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: mul_cfg_buf.as_entire_binding() },
            ],
        );

        let fft_inv_a_bg = fft_twiddle_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: a_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: twiddle_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: twiddle_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: fft_inv_cfg_buf.as_entire_binding() },
            ],
        );

        let finalize_bg = bluestein_finalize_pl.bind_group(
            &device,
            &[
                wgpu::BindGroupEntry { binding: 0, resource: a_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: chirp_conj_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: chirp_conj_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: beam_re_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: beam_im_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: finalize_cfg_buf.as_entire_binding() },
            ],
        );

        let mat_cfg = MatConfig {
            m: n_beams as u32,
            k: n_beams as u32,
            n: n_freq as u32,
            _pad: 0,
        };
        queue.write_buffer(&mat_cfg_buf, 0, bytemuck::bytes_of(&mat_cfg));

        let fft_fwd_cfg = FftTwConfig {
            n: fft_m as u32,
            nBeams: n_beams as u32,
            inverse: 0,
            _pad: 0,
        };
        queue.write_buffer(&fft_fwd_cfg_buf, 0, bytemuck::bytes_of(&fft_fwd_cfg));

        let fft_inv_cfg = FftTwConfig {
            n: fft_m as u32,
            nBeams: n_beams as u32,
            inverse: 1,
            _pad: 0,
        };
        queue.write_buffer(&fft_inv_cfg_buf, 0, bytemuck::bytes_of(&fft_inv_cfg));

        let prepare_cfg = PrepareConfig {
            nBeams: n_beams as u32,
            nFreq: n_freq as u32,
            m: fft_m as u32,
            _pad: 0,
        };
        queue.write_buffer(&prepare_cfg_buf, 0, bytemuck::bytes_of(&prepare_cfg));

        let mul_cfg = MulConfig {
            n: (n_beams * fft_m) as u32,
            m: fft_m as u32,
            _pad: [0; 2],
        };
        queue.write_buffer(&mul_cfg_buf, 0, bytemuck::bytes_of(&mul_cfg));

        Self::precompute_static_data(
            &device,
            &queue,
            &chirp_conj_re_buf,
            &chirp_conj_im_buf,
            &chirp_fft_re_buf,
            &chirp_fft_im_buf,
            &twiddle_re_buf,
            &twiddle_im_buf,
            n_freq,
            fft_m,
        );

        let timestamp_period = queue.get_timestamp_period();
        let query_bytes = (NUM_TIMESTAMP_QUERIES as u64) * 8;
        let (query_set, query_resolve_buf, query_staging_buf) = if supports_timestamps {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                count: NUM_TIMESTAMP_QUERIES,
                ty: wgpu::QueryType::Timestamp,
            });
            let qr = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("query_resolve"),
                size: query_bytes,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::QUERY_RESOLVE,
                mapped_at_creation: false,
            });
            let qst = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("query_staging"),
                size: query_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(qr), Some(qst))
        } else {
            (None, None, None)
        };

        Ok(Self {
            device,
            queue,
            scatter_sum_fused_pl,
            matmul_dual_pl,
            fft_twiddle_pl,
            bluestein_prepare_pl,
            bluestein_finalize_pl,
            pointwise_mul_pl,
            depth_buf,
            normals_buf,
            reflect_buf,
            beam_corrector_buf,
            beam_re_buf,
            beam_im_buf,
            _cor_re_buf: cor_re_buf,
            _cor_im_buf: cor_im_buf,
            _chirp_conj_re_buf: chirp_conj_re_buf,
            _chirp_conj_im_buf: chirp_conj_im_buf,
            _chirp_fft_re_buf: chirp_fft_re_buf,
            _chirp_fft_im_buf: chirp_fft_im_buf,
            _twiddle_re_buf: twiddle_re_buf,
            _twiddle_im_buf: twiddle_im_buf,
            _a_re_buf: a_re_buf,
            _a_im_buf: a_im_buf,
            staging_buf,
            scatter_cfg_buf,
            _mat_cfg_buf: mat_cfg_buf,
            _fft_fwd_cfg_buf: fft_fwd_cfg_buf,
            _fft_inv_cfg_buf: fft_inv_cfg_buf,
            _prepare_cfg_buf: prepare_cfg_buf,
            finalize_cfg_buf,
            _mul_cfg_buf: mul_cfg_buf,
            scatter_sum_bg,
            matmul_dual_bg,
            prepare_bg,
            fft_fwd_a_bg,
            pointwise_mul_bg,
            fft_inv_a_bg,
            finalize_bg,
            n_beams,
            n_rays,
            n_freq,
            ray_skips,
            fft_m,
            bc_scratch: vec![0.0f32; n_beams * n_beams],
            query_set,
            query_resolve_buf,
            query_staging_buf,
            timestamp_period,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn precompute_static_data(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        chirp_conj_re: &wgpu::Buffer,
        chirp_conj_im: &wgpu::Buffer,
        chirp_fft_re: &wgpu::Buffer,
        chirp_fft_im: &wgpu::Buffer,
        tw_re_buf: &wgpu::Buffer,
        tw_im_buf: &wgpu::Buffer,
        n_freq: usize,
        fft_m: usize,
    ) {
        // Reduce n^2 mod (2 * n_freq) in integer arithmetic before multiplying by PI
        // so large n_freq (e.g. 399 or 512) retains full f32 sin/cos precision.
        let period = 2 * n_freq;
        let mut c_re = vec![0.0f64; n_freq];
        let mut c_im = vec![0.0f64; n_freq];
        let mut cc_re = vec![0.0f32; n_freq];
        let mut cc_im = vec![0.0f32; n_freq];
        for n in 0..n_freq {
            let rem = ((n as u64) * (n as u64)) % (period as u64);
            let angle = std::f64::consts::PI * (rem as f64) / (n_freq as f64);
            let (s, c) = angle.sin_cos();
            c_re[n] = c;
            c_im[n] = s;
            cc_re[n] = c as f32;
            cc_im[n] = (-s) as f32;
        }
        queue.write_buffer(chirp_conj_re, 0, bytemuck::cast_slice(&cc_re));
        queue.write_buffer(chirp_conj_im, 0, bytemuck::cast_slice(&cc_im));

        let mut p_re = vec![0.0f64; fft_m];
        let mut p_im = vec![0.0f64; fft_m];
        p_re[..n_freq].copy_from_slice(&c_re[..n_freq]);
        p_im[..n_freq].copy_from_slice(&c_im[..n_freq]);
        for i in (fft_m - n_freq + 1)..fft_m {
            let idx = fft_m - i;
            p_re[i] = c_re[idx];
            p_im[i] = c_im[idx];
        }
        Self::cpu_radix2_fft_f64(&mut p_re, &mut p_im, false);
        let p_re_f32: Vec<f32> = p_re.into_iter().map(|v| v as f32).collect();
        let p_im_f32: Vec<f32> = p_im.into_iter().map(|v| v as f32).collect();
        queue.write_buffer(chirp_fft_re, 0, bytemuck::cast_slice(&p_re_f32));
        queue.write_buffer(chirp_fft_im, 0, bytemuck::cast_slice(&p_im_f32));

        let (tw_re, tw_im) = make_twiddle(fft_m);
        queue.write_buffer(tw_re_buf, 0, bytemuck::cast_slice(&tw_re));
        queue.write_buffer(tw_im_buf, 0, bytemuck::cast_slice(&tw_im));

        queue.submit(std::iter::empty());
        device.poll(wgpu::Maintain::Wait);
    }

    fn cpu_radix2_fft_f64(re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = re.len();
        assert!(n.is_power_of_two());
        let num_stages = n.trailing_zeros() as usize;

        for i in 0..n {
            let mut j = 0;
            for k in 0..num_stages {
                if (i >> k) & 1 != 0 {
                    j |= 1 << (num_stages - 1 - k);
                }
            }
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign: f64 = if inverse { 1.0 } else { -1.0 };
        for stage in 0..num_stages {
            let half_size = 1 << stage;
            let full_size = half_size << 1;
            for k in 0..(n / 2) {
                let group = k / half_size;
                let pair = k % half_size;
                let i = group * full_size + pair;
                let j = i + half_size;
                let angle =
                    sign * 2.0 * std::f64::consts::PI * (pair as f64) / (full_size as f64);
                let (tw_im, tw_re) = angle.sin_cos();
                let a_re = re[i];
                let a_im = im[i];
                let b_re = re[j];
                let b_im = im[j];
                let tb_re = b_re * tw_re - b_im * tw_im;
                let tb_im = b_re * tw_im + b_im * tw_re;
                re[i] = a_re + tb_re;
                im[i] = a_im + tb_im;
                re[j] = a_re - tb_re;
                im[j] = a_im - tb_im;
            }
        }
        if inverse {
            let scale = 1.0 / n as f64;
            for x in re.iter_mut() {
                *x *= scale;
            }
            for x in im.iter_mut() {
                *x *= scale;
            }
        }
    }

    pub fn run_simple(
        &mut self,
        depth: &[f32],
        normals: &[f32],
        reflectivity: &[f32],
        out_real: &mut [f32],
        out_imag: &mut [f32],
    ) -> Result<SonarWgpuRunTimings, String> {
        let beam_corrector = vec![1.0f32; self.n_beams * self.n_beams];
        let bc_sum = self.n_beams as f32;
        self.run(
            depth,
            normals,
            reflectivity,
            &beam_corrector,
            1500.0,
            16000.0,
            50000.0,
            1.0,
            0.1,
            1.0,
            200.0,
            bc_sum,
            0,
            out_real,
            out_imag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(non_snake_case)]
    pub fn run(
        &mut self,
        depth: &[f32],
        normals: &[f32],
        reflectivity: &[f32],
        beamCorrector: &[f32],
        soundSpeed: f32,
        bandwidth: f32,
        _sonarFreq: f32,
        sourceLevel: f32,
        attenuation: f32,
        areaScaler: f32,
        maxDistance: f32,
        beamCorrectorSum: f32,
        frameSeed: u32,
        out_real: &mut [f32],
        out_imag: &mut [f32],
    ) -> Result<SonarWgpuRunTimings, String> {
        let total_start = Instant::now();

        let exp = self.n_rays * self.n_beams;
        if depth.len() != exp {
            return Err(format!("depth len mismatch: {} vs {}", depth.len(), exp));
        }
        if reflectivity.len() != exp {
            return Err("reflectivity len mismatch".to_string());
        }
        if normals.len() != exp * 3 {
            return Err("normals len mismatch".to_string());
        }
        if beamCorrector.len() != self.n_beams * self.n_beams {
            return Err("beam_corrector len mismatch".to_string());
        }
        let out_n = self.n_beams * self.n_freq;
        if out_real.len() != out_n || out_imag.len() != out_n {
            return Err("output len mismatch".to_string());
        }
        if !soundSpeed.is_finite() || soundSpeed <= 0.0 {
            return Err("sound_speed invalid".to_string());
        }
        if !bandwidth.is_finite() || bandwidth <= 0.0 {
            return Err("bandwidth invalid".to_string());
        }
        if !sourceLevel.is_finite()
            || !attenuation.is_finite()
            || !areaScaler.is_finite()
            || areaScaler < 0.0
            || !maxDistance.is_finite()
            || maxDistance <= 0.0
            || !beamCorrectorSum.is_finite()
        {
            return Err("acoustic parameters invalid".to_string());
        }

        let delta_f = bandwidth / self.n_freq as f32;
        let pref = 1e-6_f32;
        let sourceTerm = (10.0_f32.powf(sourceLevel / 10.0)).sqrt() * pref;
        let mut timings = SonarWgpuRunTimings::default();

        let t_upload = Instant::now();
        self.queue
            .write_buffer(&self.depth_buf, 0, bytemuck::cast_slice(depth));
        self.queue
            .write_buffer(&self.normals_buf, 0, bytemuck::cast_slice(normals));
        self.queue
            .write_buffer(&self.reflect_buf, 0, bytemuck::cast_slice(reflectivity));

        let norm = if beamCorrectorSum.abs() > 1e-12 {
            1.0 / beamCorrectorSum
        } else {
            1.0
        };
        for (dst, &src) in self.bc_scratch.iter_mut().zip(beamCorrector.iter()) {
            *dst = src * norm;
        }
        self.queue.write_buffer(
            &self.beam_corrector_buf,
            0,
            bytemuck::cast_slice(&self.bc_scratch),
        );

        let scatter_cfg = ScatterConfig {
            nBeams: self.n_beams as u32,
            nRays: self.n_rays as u32,
            nFreq: self.n_freq as u32,
            raySkips: self.ray_skips as u32,
            soundSpeed,
            delta_f,
            sourceTerm,
            attenuation,
            areaScaler,
            maxDistance,
            frameSeed,
            _pad: 0,
        };
        self.queue
            .write_buffer(&self.scatter_cfg_buf, 0, bytemuck::bytes_of(&scatter_cfg));

        let finalize_cfg = FinalizeConfig {
            nBeams: self.n_beams as u32,
            nFreq: self.n_freq as u32,
            m: self.fft_m as u32,
            delta_f,
        };
        self.queue
            .write_buffer(&self.finalize_cfg_buf, 0, bytemuck::bytes_of(&finalize_cfg));

        timings.upload_us = duration_us(t_upload.elapsed()).max(1);

        let mut enc = self.device.create_command_encoder(&Default::default());

        macro_rules! pass {
            ($enc:expr, $label:expr, $idx:expr) => {{
                let timestamp_writes =
                    self.query_set
                        .as_ref()
                        .map(|qs| wgpu::ComputePassTimestampWrites {
                            query_set: qs,
                            beginning_of_pass_write_index: Some($idx * 2),
                            end_of_pass_write_index: Some($idx * 2 + 1),
                        });
                $enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some($label),
                    timestamp_writes,
                })
            }};
        }

        // Stage 1+2: Fused scatter + beam sum
        {
            let t_scatter = Instant::now();
            let mut pass = pass!(enc, "scatter_sum", 0);
            pass.set_pipeline(&self.scatter_sum_fused_pl.pipeline);
            pass.set_bind_group(0, &self.scatter_sum_bg, &[]);
            pass.dispatch_workgroups(self.n_freq as u32, self.n_beams as u32, 1);
            drop(pass);
            timings.scatter_us = duration_us(t_scatter.elapsed()).max(1);
            timings.beam_sum_us = 1;
        }

        // Stage 3: Beam pattern correction (dual matmul)
        {
            let t_cor = Instant::now();
            let mut pass = pass!(enc, "matmul_dual", 1);
            pass.set_pipeline(&self.matmul_dual_pl.pipeline);
            pass.set_bind_group(0, &self.matmul_dual_bg, &[]);
            let wx = (self.n_freq as u32).div_ceil(16);
            let wy = (self.n_beams as u32).div_ceil(16);
            pass.dispatch_workgroups(wx, wy, 1);
            drop(pass);
            timings.correction_us = duration_us(t_cor.elapsed()).max(1);
        }

        // Stage 4: Bluestein forward DFT
        // a = cor * conj(chirp) -> FFT(a) -> a *= FFT(chirp) -> IFFT(a) -> beam = a * conj(chirp) * delta_f
        {
            let t_dft = Instant::now();
            let m_groups = ((self.n_beams * self.fft_m) as u32).div_ceil(256);
            let f_groups = ((self.n_beams * self.n_freq) as u32).div_ceil(256);

            {
                let mut pass = pass!(enc, "bluestein_prepare", 2);
                pass.set_pipeline(&self.bluestein_prepare_pl.pipeline);
                pass.set_bind_group(0, &self.prepare_bg, &[]);
                pass.dispatch_workgroups(m_groups, 1, 1);
            }
            {
                let mut pass = pass!(enc, "fft_fwd", 3);
                pass.set_pipeline(&self.fft_twiddle_pl.pipeline);
                pass.set_bind_group(0, &self.fft_fwd_a_bg, &[]);
                pass.dispatch_workgroups(self.n_beams as u32, 1, 1);
            }
            {
                let mut pass = pass!(enc, "pointwise_mul", 4);
                pass.set_pipeline(&self.pointwise_mul_pl.pipeline);
                pass.set_bind_group(0, &self.pointwise_mul_bg, &[]);
                pass.dispatch_workgroups(m_groups, 1, 1);
            }
            {
                let mut pass = pass!(enc, "fft_inv", 5);
                pass.set_pipeline(&self.fft_twiddle_pl.pipeline);
                pass.set_bind_group(0, &self.fft_inv_a_bg, &[]);
                pass.dispatch_workgroups(self.n_beams as u32, 1, 1);
            }
            {
                let mut pass = pass!(enc, "bluestein_finalize", 6);
                pass.set_pipeline(&self.bluestein_finalize_pl.pipeline);
                pass.set_bind_group(0, &self.finalize_bg, &[]);
                pass.dispatch_workgroups(f_groups, 1, 1);
            }
            timings.dft_us = duration_us(t_dft.elapsed()).max(1);
        }

        let beam_bytes = (self.n_beams * self.n_freq * size_of::<f32>()) as u64;
        enc.copy_buffer_to_buffer(&self.beam_re_buf, 0, &self.staging_buf, 0, beam_bytes);
        enc.copy_buffer_to_buffer(
            &self.beam_im_buf,
            0,
            &self.staging_buf,
            beam_bytes,
            beam_bytes,
        );

        let query_bytes = (NUM_TIMESTAMP_QUERIES as u64) * 8;
        if let (Some(qs), Some(qr), Some(qst)) = (
            &self.query_set,
            &self.query_resolve_buf,
            &self.query_staging_buf,
        ) {
            enc.resolve_query_set(qs, 0..NUM_TIMESTAMP_QUERIES, qr, 0);
            enc.copy_buffer_to_buffer(qr, 0, qst, 0, query_bytes);
        }

        self.queue.submit([enc.finish()]);

        // Readback: wait for both staging_buf and (if enabled) query_staging_buf
        // so neither buffer can remain mapped into the next frame.
        let t_readback = Instant::now();
        let slice = self.staging_buf.slice(..);
        let q_slice = self.query_staging_buf.as_ref().map(|b| b.slice(..));

        let (tx, rx) = mpsc::channel();
        let (tx_q, rx_q) = mpsc::channel();

        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Some(qs) = &q_slice {
            qs.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_q.send(res);
            });
        }

        let timeout_ms = parse_u64_env("SONAR_WGPU_MAP_TIMEOUT_MS", 5000);
        let timeout = Instant::now() + Duration::from_millis(timeout_ms);
        let mut main_res: Option<Result<(), wgpu::BufferAsyncError>> = None;
        let mut query_res: Option<Result<(), wgpu::BufferAsyncError>> = if q_slice.is_some() {
            None
        } else {
            Some(Ok(()))
        };

        while main_res.is_none() || query_res.is_none() {
            self.device.poll(wgpu::Maintain::Poll);
            if main_res.is_none() {
                if let Ok(res) = rx.try_recv() {
                    main_res = Some(res);
                }
            }
            if query_res.is_none() {
                if let Ok(res) = rx_q.try_recv() {
                    query_res = Some(res);
                }
            }
            if main_res.is_some() && query_res.is_some() {
                break;
            }
            if Instant::now() > timeout {
                self.staging_buf.unmap();
                if let Some(qst) = &self.query_staging_buf {
                    qst.unmap();
                }
                return Err(format!("map_async timed out after {timeout_ms} ms"));
            }
            std::thread::yield_now();
        }

        if let Some(qs) = q_slice {
            if let Some(Ok(())) = query_res {
                let data = qs.get_mapped_range();
                let times: &[u64] = bytemuck::cast_slice(&data);
                if times.len() >= NUM_TIMESTAMP_QUERIES as usize {
                    let us = |idx: usize| -> u64 {
                        let start = times[idx * 2];
                        let end = times[idx * 2 + 1];
                        if start > 0 && end >= start {
                            ((end - start) as f32 * self.timestamp_period / 1000.0) as u64
                        } else {
                            1
                        }
                    };
                    timings.scatter_us = us(0);
                    timings.beam_sum_us = 1;
                    timings.correction_us = us(1);
                    timings.dft_us = us(2) + us(3) + us(4) + us(5) + us(6);
                }
                drop(data);
            }
            if let Some(qst) = &self.query_staging_buf {
                qst.unmap();
            }
        }

        if let Some(Err(e)) = main_res {
            self.staging_buf.unmap();
            return Err(format!("map_async failed: {e:?}"));
        }

        let data = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&data);
        let n = self.n_beams * self.n_freq;
        out_real.copy_from_slice(&floats[..n]);
        out_imag.copy_from_slice(&floats[n..2 * n]);
        drop(data);
        self.staging_buf.unmap();

        timings.readback_us = duration_us(t_readback.elapsed()).max(1);
        timings.total_us = duration_us(total_start.elapsed()).max(1);
        Ok(timings)
    }
}

// C ABI

#[no_mangle]
pub extern "C" fn sonar_wgpu_create(
    n_beams: i32,
    n_rays: i32,
    n_freq: i32,
    ray_skips: i32,
) -> *mut SonarWgpuContext {
    let res = catch_unwind(|| {
        if n_beams <= 0 || n_rays <= 0 || n_freq <= 0 || ray_skips <= 0 {
            eprintln!("[sonar_wgpu] Invalid dimensions");
            return std::ptr::null_mut();
        }
        match SonarWgpuContext::new(
            n_beams as usize,
            n_rays as usize,
            n_freq as usize,
            ray_skips as usize,
        ) {
            Ok(ctx) => Box::into_raw(Box::new(ctx)),
            Err(e) => {
                eprintln!("[sonar_wgpu] create failed: {e}");
                std::ptr::null_mut()
            }
        }
    });
    res.unwrap_or_else(|_| {
        eprintln!("[sonar_wgpu] panic in sonar_wgpu_create");
        std::ptr::null_mut()
    })
}

#[allow(clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
pub extern "C" fn sonar_wgpu_destroy(ctx: *mut SonarWgpuContext) {
    if ctx.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(ctx));
    }));
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn sonar_wgpu_run(
    ctx: *mut SonarWgpuContext,
    depth: *const f32,
    normals: *const f32,
    reflectivity: *const f32,
    beamCorrector: *const f32,
    soundSpeed: f32,
    bandwidth: f32,
    sonarFreq: f32,
    sourceLevel: f32,
    attenuation: f32,
    areaScaler: f32,
    maxDistance: f32,
    beamCorrectorSum: f32,
    frameSeed: u32,
    out_real: *mut f32,
    out_imag: *mut f32,
) {
    sonar_wgpu_run_profiled(
        ctx,
        depth,
        normals,
        reflectivity,
        beamCorrector,
        soundSpeed,
        bandwidth,
        sonarFreq,
        sourceLevel,
        attenuation,
        areaScaler,
        maxDistance,
        beamCorrectorSum,
        frameSeed,
        out_real,
        out_imag,
        std::ptr::null_mut(),
    );
}

#[allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref)]
#[no_mangle]
#[allow(non_snake_case)]
pub extern "C" fn sonar_wgpu_run_profiled(
    ctx: *mut SonarWgpuContext,
    depth: *const f32,
    normals: *const f32,
    reflectivity: *const f32,
    beamCorrector: *const f32,
    soundSpeed: f32,
    bandwidth: f32,
    sonarFreq: f32,
    sourceLevel: f32,
    attenuation: f32,
    areaScaler: f32,
    maxDistance: f32,
    beamCorrectorSum: f32,
    frameSeed: u32,
    out_real: *mut f32,
    out_imag: *mut f32,
    timings_out: *mut SonarWgpuRunTimings,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null()
            || depth.is_null()
            || normals.is_null()
            || reflectivity.is_null()
            || beamCorrector.is_null()
            || out_real.is_null()
            || out_imag.is_null()
            || out_real == out_imag
        {
            eprintln!("[sonar_wgpu] Invalid or aliased pointer passed");
            return;
        }
        let c = unsafe { &mut *ctx };
        let n = c.n_rays * c.n_beams;
        let o = c.n_beams * c.n_freq;

        let depth_s = unsafe { std::slice::from_raw_parts(depth, n) };
        let norms_s = unsafe { std::slice::from_raw_parts(normals, n * 3) };
        let refl_s = unsafe { std::slice::from_raw_parts(reflectivity, n) };
        let bc_s = unsafe { std::slice::from_raw_parts(beamCorrector, c.n_beams * c.n_beams) };
        let out_r = unsafe { std::slice::from_raw_parts_mut(out_real, o) };
        let out_i = unsafe { std::slice::from_raw_parts_mut(out_imag, o) };

        match c.run(
            depth_s,
            norms_s,
            refl_s,
            bc_s,
            soundSpeed,
            bandwidth,
            sonarFreq,
            sourceLevel,
            attenuation,
            areaScaler,
            maxDistance,
            beamCorrectorSum,
            frameSeed,
            out_r,
            out_i,
        ) {
            Ok(t) => {
                if !timings_out.is_null() {
                    unsafe {
                        *timings_out = t;
                    }
                }
            }
            Err(e) => {
                eprintln!("[sonar_wgpu] run error: {e}");
                out_r.fill(0.0);
                out_i.fill(0.0);
                if !timings_out.is_null() {
                    unsafe {
                        *timings_out = SonarWgpuRunTimings::default();
                    }
                }
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn ref_pcg32(seed: u32) -> u32 {
        let s = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        let word = ((s >> ((s >> 28).wrapping_add(4))) ^ s).wrapping_mul(277803737);
        (word >> 22) ^ word
    }

    fn ref_rand_f32(state: &mut u32) -> f32 {
        *state = ref_pcg32(*state);
        (*state as f32) / 4294967296.0
    }

    fn ref_rand_normal(state: &mut u32) -> f32 {
        let u1 = ref_rand_f32(state) + 1e-10;
        let u2 = ref_rand_f32(state);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Independent CPU reference implementing scatter + beam correction + O(N^2) direct DFT.
    #[allow(clippy::too_many_arguments)]
    fn cpu_reference_pipeline(
        n_beams: usize,
        n_rays: usize,
        n_freq: usize,
        ray_skips: usize,
        depth: &[f32],
        normals: &[f32],
        reflectivity: &[f32],
        beam_corrector: &[f32],
        sound_speed: f32,
        bandwidth: f32,
        source_level: f32,
        attenuation: f32,
        area_scaler: f32,
        max_distance: f32,
        beam_corrector_sum: f32,
        frame_seed: u32,
    ) -> (Vec<f64>, Vec<f64>) {
        let delta_f = (bandwidth as f64) / (n_freq as f64);
        let source_term = (10.0_f64.powf(source_level as f64 / 10.0)).sqrt() * 1e-6;
        let kw_factor = std::f64::consts::TAU / (sound_speed as f64);
        let n_rays_skipped = n_rays / ray_skips;

        // Stage 1+2: scatter + sum (freq-major: freq * n_beams + beam)
        let mut p_re = vec![0.0f64; n_freq * n_beams];
        let mut p_im = vec![0.0f64; n_freq * n_beams];
        #[allow(clippy::manual_is_multiple_of)]
        let is_even = n_freq % 2 == 0;
        for freq in 0..n_freq {
            let freq_hz = if is_even {
                delta_f * (-(n_freq as f64) + 2.0 * ((freq as f64) + 1.0)) * 0.5
            } else {
                delta_f * (-((n_freq - 1) as f64) + 2.0 * ((freq as f64) + 1.0)) * 0.5
            };
            for beam in 0..n_beams {
                let mut acc_re = 0.0f64;
                let mut acc_im = 0.0f64;
                for active_ray in 0..n_rays_skipped {
                    let ray = active_ray * ray_skips;
                    let flat_idx = ray * n_beams + beam;
                    let r = depth[flat_idx];
                    let nz = normals[flat_idx * 3 + 2];
                    let rf = reflectivity[flat_idx].max(0.0);
                    if r > 0.0 && r <= max_distance && rf > 0.0 {
                        let incidence = (nz.clamp(-1.0, 1.0) as f64).acos();
                        let lambert_sqrt = (rf as f64).sqrt() * incidence.cos();
                        let r_s = (r.max(0.01)) as f64;
                        let prop = (1.0 / (r_s * r_s)) * (-2.0 * (attenuation as f64) * r_s).exp();
                        let area_sqrt = (r_s * (area_scaler as f64)).sqrt();

                        let mut rng = frame_seed ^ ((flat_idx as u32).wrapping_mul(2654435761));
                        let xi_z = ref_rand_normal(&mut rng) as f64;
                        let xi_y = ref_rand_normal(&mut rng) as f64;

                        let scale = std::f64::consts::FRAC_1_SQRT_2
                            * source_term
                            * prop
                            * lambert_sqrt
                            * area_sqrt;
                        let amp_re = xi_z * scale;
                        let amp_im = xi_y * scale;

                        let phase = 2.0 * kw_factor * freq_hz * r_s;
                        let (s, c) = phase.sin_cos();
                        acc_re += amp_re * c - amp_im * s;
                        acc_im += amp_re * s + amp_im * c;
                    }
                }
                p_re[freq * n_beams + beam] = acc_re;
                p_im[freq * n_beams + beam] = acc_im;
            }
        }

        // Stage 3: beam corrector matmul (col-major bc[k * n_beams + beam] / sum -> beam-major)
        let norm = if beam_corrector_sum.abs() > 1e-12 {
            1.0 / (beam_corrector_sum as f64)
        } else {
            1.0
        };
        let mut cor_re = vec![0.0f64; n_beams * n_freq];
        let mut cor_im = vec![0.0f64; n_beams * n_freq];
        for beam in 0..n_beams {
            for freq in 0..n_freq {
                let mut sr = 0.0f64;
                let mut si = 0.0f64;
                for k in 0..n_beams {
                    let w = (beam_corrector[k * n_beams + beam] as f64) * norm;
                    sr += w * p_re[freq * n_beams + k];
                    si += w * p_im[freq * n_beams + k];
                }
                cor_re[beam * n_freq + freq] = sr;
                cor_im[beam * n_freq + freq] = si;
            }
        }

        // Stage 4: direct O(N^2) forward DFT scaled by delta_f
        let mut out_re = vec![0.0f64; n_beams * n_freq];
        let mut out_im = vec![0.0f64; n_beams * n_freq];
        for beam in 0..n_beams {
            for k in 0..n_freq {
                let mut sr = 0.0f64;
                let mut si = 0.0f64;
                for n in 0..n_freq {
                    let angle =
                        -2.0 * std::f64::consts::PI * ((n * k) as f64) / (n_freq as f64);
                    let (s, c) = angle.sin_cos();
                    let xr = cor_re[beam * n_freq + n];
                    let xi = cor_im[beam * n_freq + n];
                    sr += xr * c - xi * s;
                    si += xr * s + xi * c;
                }
                out_re[beam * n_freq + k] = sr * delta_f;
                out_im[beam * n_freq + k] = si * delta_f;
            }
        }
        (out_re, out_im)
    }

    fn assert_pipeline_matches_cpu(n_beams: usize, n_rays: usize, n_freq: usize, ray_skips: usize) {
        let mut ctx = match SonarWgpuContext::new(n_beams, n_rays, n_freq, ray_skips) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("No GPU available, skipping: {e}");
                return;
            }
        };

        let total = n_rays * n_beams;
        let mut depth = vec![0.0f32; total];
        let mut normals = vec![0.0f32; total * 3];
        let mut reflectivity = vec![0.0f32; total];
        for r in 0..n_rays {
            for b in 0..n_beams {
                let idx = r * n_beams + b;
                depth[idx] = 8.0 + 0.35 * (r as f32) + 0.17 * (b as f32);
                normals[idx * 3] = 0.1;
                normals[idx * 3 + 1] = -0.1;
                normals[idx * 3 + 2] = 0.95 - 0.02 * ((r + b) % 5) as f32;
                reflectivity[idx] = 0.4 + 0.15 * ((r * 3 + b) % 4) as f32;
            }
        }

        // Non-identity, non-symmetric beam corrector matrix (col-major: k * n_beams + beam)
        let mut bc = vec![0.0f32; n_beams * n_beams];
        for beam in 0..n_beams {
            for k in 0..n_beams {
                bc[k * n_beams + beam] = if beam == k {
                    1.0
                } else {
                    0.12 / (1.0 + (beam as f32 - k as f32).abs())
                };
            }
        }

        let sound_speed = 1500.0f32;
        let bandwidth = 29900.0f32;
        let sonar_freq = 300_000.0f32;
        let source_level = 220.0f32;
        let attenuation = 0.001f32;
        let area_scaler = 0.0001f32;
        let max_distance = 100.0f32;
        let bc_sum = 1.25f32;
        let seed = 1337u32;

        let mut gpu_re = vec![0.0f32; n_beams * n_freq];
        let mut gpu_im = vec![0.0f32; n_beams * n_freq];
        ctx.run(
            &depth,
            &normals,
            &reflectivity,
            &bc,
            sound_speed,
            bandwidth,
            sonar_freq,
            source_level,
            attenuation,
            area_scaler,
            max_distance,
            bc_sum,
            seed,
            &mut gpu_re,
            &mut gpu_im,
        )
        .expect("GPU run failed");

        let (ref_re, ref_im) = cpu_reference_pipeline(
            n_beams,
            n_rays,
            n_freq,
            ray_skips,
            &depth,
            &normals,
            &reflectivity,
            &bc,
            sound_speed,
            bandwidth,
            source_level,
            attenuation,
            area_scaler,
            max_distance,
            bc_sum,
            seed,
        );

        let max_ref_mag = ref_re
            .iter()
            .zip(ref_im.iter())
            .map(|(r, i)| r.hypot(*i))
            .fold(0.0f64, f64::max);
        assert!(max_ref_mag > 1e-6, "reference output unexpectedly tiny");

        let mut max_err = 0.0f64;
        for idx in 0..(n_beams * n_freq) {
            assert!(gpu_re[idx].is_finite() && gpu_im[idx].is_finite());
            let dr = (gpu_re[idx] as f64) - ref_re[idx];
            let di = (gpu_im[idx] as f64) - ref_im[idx];
            max_err = max_err.max(dr.hypot(di));
        }
        let rel_err = max_err / max_ref_mag;
        assert!(
            rel_err < 1e-3,
            "pipeline mismatch for ({n_beams}b, {n_rays}r, {n_freq}f, skip={ray_skips}): rel_err={rel_err:.3e}, max_err={max_err:.3e}, max_ref={max_ref_mag:.3e}"
        );
    }

    #[test]
    fn test_full_pipeline_matches_cpu_reference_pow2() {
        let _guard = TEST_LOCK.lock().expect("lock poisoned");
        assert_pipeline_matches_cpu(4, 8, 16, 1);
    }

    #[test]
    fn test_full_pipeline_matches_cpu_reference_non_pow2() {
        let _guard = TEST_LOCK.lock().expect("lock poisoned");
        assert_pipeline_matches_cpu(4, 10, 13, 2);
        // BlueView P900 uses 399 frequency bins (non-power-of-two -> fft_m=1024).
        assert_pipeline_matches_cpu(2, 4, 399, 1);
    }

    #[test]
    fn test_full_pipeline_n_freq_one() {
        let _guard = TEST_LOCK.lock().expect("lock poisoned");
        assert_pipeline_matches_cpu(2, 4, 1, 1);
    }

    #[test]
    fn test_invalid_inputs_rejected() {
        let _guard = TEST_LOCK.lock().expect("lock poisoned");
        assert!(SonarWgpuContext::new(0, 8, 16, 1).is_err());
        assert!(SonarWgpuContext::new(4, 2, 16, 4).is_err());
        assert!(SonarWgpuContext::new(4, 8, 513, 1).is_err());
        assert!(sonar_wgpu_create(4, 8, 16, 0).is_null());
        assert!(sonar_wgpu_create(4, 8, 16, -2).is_null());
        assert!(sonar_wgpu_create(4, 8, 513, 1).is_null());

        if let Ok(mut ctx) = SonarWgpuContext::new(2, 4, 8, 1) {
            let depth = vec![10.0f32; 8];
            let normals = vec![0.0f32; 24];
            let refl = vec![1.0f32; 8];
            let bc = vec![1.0f32; 4];
            let mut out_r = vec![0.0f32; 16];
            let mut out_i = vec![0.0f32; 16];
            assert!(ctx
                .run(
                    &depth, &normals, &refl, &bc,
                    1500.0, 1000.0, 300_000.0, f32::NAN, 0.001, 0.0001, 100.0, 1.0, 1,
                    &mut out_r, &mut out_i,
                )
                .is_err());
            assert!(ctx
                .run(
                    &depth, &normals, &refl, &bc,
                    1500.0, 1000.0, 300_000.0, 220.0, 0.001, 0.0001, -5.0, 1.0, 1,
                    &mut out_r, &mut out_i,
                )
                .is_err());
        }
    }

    #[test]
    fn test_c_abi_flat_seafloor() {
        let _guard = TEST_LOCK.lock().expect("lock poisoned");
        let (n_beams, n_rays, n_freq) = (8, 16, 16);
        let ctx_ptr = sonar_wgpu_create(n_beams as i32, n_rays as i32, n_freq as i32, 1);
        if ctx_ptr.is_null() {
            eprintln!("No GPU available, skipping");
            return;
        }

        let total = n_rays * n_beams;
        let depth = vec![10.0f32; total];
        let mut normals = vec![0.0f32; total * 3];
        for i in 0..total {
            normals[i * 3 + 2] = 1.0;
        }
        let reflectivity = vec![1.0f32; total];
        let mut bc = vec![0.0f32; n_beams * n_beams];
        for b in 0..n_beams {
            bc[b * n_beams + b] = 1.0;
        }

        let mut out_real = vec![0.0f32; n_beams * n_freq];
        let mut out_imag = vec![0.0f32; n_beams * n_freq];
        let mut timings = SonarWgpuRunTimings::default();

        sonar_wgpu_run_profiled(
            ctx_ptr,
            depth.as_ptr(),
            normals.as_ptr(),
            reflectivity.as_ptr(),
            bc.as_ptr(),
            1500.0,
            1000.0,
            300_000.0,
            220.0,
            0.001,
            0.0001,
            1000.0,
            1.0,
            42u32,
            out_real.as_mut_ptr(),
            out_imag.as_mut_ptr(),
            &mut timings,
        );

        let (ref_re, ref_im) = cpu_reference_pipeline(
            n_beams,
            n_rays,
            n_freq,
            1,
            &depth,
            &normals,
            &reflectivity,
            &bc,
            1500.0,
            1000.0,
            220.0,
            0.001,
            0.0001,
            1000.0,
            1.0,
            42u32,
        );
        let max_ref = ref_re
            .iter()
            .zip(ref_im.iter())
            .map(|(r, i)| r.hypot(*i))
            .fold(0.0f64, f64::max);
        let mut max_err = 0.0f64;
        for idx in 0..(n_beams * n_freq) {
            assert!(out_real[idx].is_finite() && out_imag[idx].is_finite());
            max_err = max_err.max(
                ((out_real[idx] as f64) - ref_re[idx])
                    .hypot((out_imag[idx] as f64) - ref_im[idx]),
            );
        }
        assert!(max_err / max_ref < 1e-3);
        assert!(timings.total_us > 0);
        sonar_wgpu_destroy(ctx_ptr);
    }
}
