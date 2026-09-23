use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use sonar_wgpu::SonarWgpuContext;

fn make_depth(n_rays: usize, n_beams: usize) -> Vec<f32> {
    vec![10.0f32; n_rays * n_beams]
}

fn make_normals(n_rays: usize, n_beams: usize) -> Vec<f32> {
    let mut n = vec![0.0f32; n_rays * n_beams * 3];
    for i in 0..(n_rays * n_beams) {
        n[i * 3 + 2] = 1.0;
    }
    n
}

fn make_reflectivity(n_rays: usize, n_beams: usize) -> Vec<f32> {
    vec![1.0f32; n_rays * n_beams]
}

fn make_beam_corrector(n_beams: usize) -> Vec<f32> {
    let mut bc = vec![0.0f32; n_beams * n_beams];
    for b in 0..n_beams {
        bc[b * n_beams + b] = 1.0;
    }
    bc
}

fn bench_sonar_frame(c: &mut Criterion) {
    let mut group = c.benchmark_group("sonar_frame");
    group.sample_size(20);

    for &(beams, rays, freq) in &[
        (8, 16, 16),
        (64, 100, 32),
        (128, 200, 32),
        (512, 399, 64),
        (512, 399, 399),
    ] {
        let label = format!("{beams}b_{rays}r_{freq}f");
        let mut ctx = match SonarWgpuContext::new(beams, rays, freq, 1) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[bench] Skipping {label}: {e}");
                continue;
            }
        };

        let depth = make_depth(rays, beams);
        let normals = make_normals(rays, beams);
        let reflectivity = make_reflectivity(rays, beams);
        let bc = make_beam_corrector(beams);
        let mut out_real = vec![0.0f32; beams * freq];
        let mut out_imag = vec![0.0f32; beams * freq];

        ctx.run(
            &depth,
            &normals,
            &reflectivity,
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
        .expect("warmup run failed");

        group.bench_with_input(BenchmarkId::new("total_frame", &label), &label, |b, _| {
            b.iter(|| {
                ctx.run(
                    &depth,
                    &normals,
                    &reflectivity,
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
                .expect("run failed")
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_sonar_frame);
criterion_main!(benches);
