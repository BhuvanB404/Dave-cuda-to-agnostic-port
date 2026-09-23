//! Per-stage timing profiler for sonar_wgpu.
//!
//! Run with GPU timestamps:
//!   SONAR_WGPU_ENABLE_TIMESTAMPS=1 cargo test --release --test profile_stages -- --nocapture

use sonar_wgpu::SonarWgpuContext;

fn make_depth(n_rays: usize, n_beams: usize) -> Vec<f32> {
    vec![10.0; n_rays * n_beams]
}

fn make_normals(n_rays: usize, n_beams: usize) -> Vec<f32> {
    let mut n = vec![0.0f32; n_rays * n_beams * 3];
    for i in 0..(n_rays * n_beams) {
        n[i * 3 + 2] = 1.0;
    }
    n
}

fn make_reflectivity(n_rays: usize, n_beams: usize) -> Vec<f32> {
    vec![1.0; n_rays * n_beams]
}

fn make_beam_corrector(n_beams: usize) -> Vec<f32> {
    let mut bc = vec![0.0f32; n_beams * n_beams];
    for b in 0..n_beams {
        bc[b * n_beams + b] = 1.0;
    }
    bc
}

fn next_pow2(n: usize) -> usize {
    let mut p = 1;
    while p < n {
        p *= 2;
    }
    p
}

fn run_profiled(beams: usize, rays: usize, freq: usize) {
    let mut ctx = match SonarWgpuContext::new(beams, rays, freq, 1) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("SKIP {beams}x{rays}x{freq}: {e}");
            return;
        }
    };

    let depth = make_depth(rays, beams);
    let normals = make_normals(rays, beams);
    let refl = make_reflectivity(rays, beams);
    let bc = make_beam_corrector(beams);
    let mut out_real = vec![0.0f32; beams * freq];
    let mut out_imag = vec![0.0f32; beams * freq];

    for _ in 0..5 {
        ctx.run(
            &depth,
            &normals,
            &refl,
            &bc,
            1500.0,
            1000.0,
            300_000.0,
            220.0,
            0.001,
            0.0001,
            1000.0,
            1.0,
            42,
            &mut out_real,
            &mut out_imag,
        )
        .expect("warmup failed");
    }

    let n_iter = 20;
    let mut all_scatter = Vec::with_capacity(n_iter);
    let mut all_correction = Vec::with_capacity(n_iter);
    let mut all_dft = Vec::with_capacity(n_iter);
    let mut all_total = Vec::with_capacity(n_iter);

    for _ in 0..n_iter {
        let timings = ctx
            .run(
                &depth,
                &normals,
                &refl,
                &bc,
                1500.0,
                1000.0,
                300_000.0,
                220.0,
                0.001,
                0.0001,
                1000.0,
                1.0,
                42,
                &mut out_real,
                &mut out_imag,
            )
            .expect("profile run failed");
        all_scatter.push(timings.scatter_us);
        all_correction.push(timings.correction_us);
        all_dft.push(timings.dft_us);
        all_total.push(timings.total_us);
    }

    all_scatter.sort_unstable();
    all_correction.sort_unstable();
    all_dft.sort_unstable();
    all_total.sort_unstable();

    let median = |v: &[u64]| v[v.len() / 2];
    let p10 = |v: &[u64]| v[v.len() / 10];
    let p90 = |v: &[u64]| v[9 * v.len() / 10];

    let s = median(&all_scatter);
    let c = median(&all_correction);
    let d = median(&all_dft);
    let t = median(&all_total);
    let ts_mode = if ctx.timestamps_enabled() {
        "gpu-timestamps"
    } else {
        "cpu-encode-only (set SONAR_WGPU_ENABLE_TIMESTAMPS=1 for GPU pass times)"
    };

    println!(
        "config={beams}x{rays}x{freq} fft_m={} mode={ts_mode}",
        next_pow2(2 * freq - 1).max(2)
    );
    println!(
        "  scatter+sum : p10={:>6} us  med={:>6} us  p90={:>6} us",
        p10(&all_scatter),
        s,
        p90(&all_scatter)
    );
    println!(
        "  correction  : p10={:>6} us  med={:>6} us  p90={:>6} us",
        p10(&all_correction),
        c,
        p90(&all_correction)
    );
    println!(
        "  dft (5 pass): p10={:>6} us  med={:>6} us  p90={:>6} us",
        p10(&all_dft),
        d,
        p90(&all_dft)
    );
    println!(
        "  total (wall): p10={:>6} us  med={:>6} us  p90={:>6} us",
        p10(&all_total),
        t,
        p90(&all_total)
    );
}

#[test]
fn profile_all_configs() {
    for &(beams, rays, freq) in &[
        (8, 16, 16),
        (64, 100, 32),
        (128, 200, 32),
        (512, 399, 64),
    ] {
        run_profiled(beams, rays, freq);
    }
}
