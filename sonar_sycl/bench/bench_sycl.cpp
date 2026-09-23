/*
 * Benchmark harness for the SYCL sonar backend.
 *
 * Build and run:
 *   cmake -B build -DCMAKE_CXX_COMPILER=icpx .
 *   cmake --build build -j2 --target sonar_sycl_bench
 *   ./build/sonar_sycl_bench > bench_results.json
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "sonar_sycl.h"

static std::vector<float> make_depth(int n_rays, int n_beams) {
    return std::vector<float>(static_cast<size_t>(n_rays) * n_beams, 10.0f);
}

static std::vector<float> make_normals(int n_rays, int n_beams) {
    std::vector<float> n(static_cast<size_t>(n_rays) * n_beams * 3, 0.0f);
    for (size_t i = 0; i < static_cast<size_t>(n_rays) * n_beams; i++) {
        n[i * 3 + 2] = 1.0f;
    }
    return n;
}

static std::vector<float> make_reflectivity(int n_rays, int n_beams) {
    return std::vector<float>(static_cast<size_t>(n_rays) * n_beams, 1.0f);
}

static std::vector<float> make_beam_corrector(int n_beams) {
    std::vector<float> bc(static_cast<size_t>(n_beams) * n_beams, 0.0f);
    for (int b = 0; b < n_beams; b++) {
        bc[static_cast<size_t>(b) * n_beams + b] = 1.0f;
    }
    return bc;
}

struct BenchResult {
    double median_us;
    double q1_us;
    double q3_us;
    double mean_us;
    double std_dev_us;
    int    n_samples;
    SonarSyclRunTimings last_timings;
};

static BenchResult run_bench(SonarSyclContext* ctx, int beams, int freq,
                             const std::vector<float>& depth,
                             const std::vector<float>& normals,
                             const std::vector<float>& refl,
                             const std::vector<float>& bc,
                             int n_samples, int n_warmup) {
    std::vector<float> out_r(static_cast<size_t>(beams) * freq, 0.0f);
    std::vector<float> out_i(static_cast<size_t>(beams) * freq, 0.0f);

    for (int i = 0; i < n_warmup; i++) {
        sonar_sycl_run(ctx, depth.data(), normals.data(), refl.data(), bc.data(),
                       1500.0f, 1000.0f, 300000.0f, 220.0f, 0.001f, 0.0001f,
                       1000.0f, 1.0f, 42, out_r.data(), out_i.data());
    }

    std::vector<double> times_us(static_cast<size_t>(n_samples));
    SonarSyclRunTimings last_t{};

    for (int i = 0; i < n_samples; i++) {
        SonarSyclRunTimings t{};
        auto t0 = std::chrono::high_resolution_clock::now();
        sonar_sycl_run_profiled(ctx, depth.data(), normals.data(), refl.data(),
                                bc.data(), 1500.0f, 1000.0f, 300000.0f, 220.0f,
                                0.001f, 0.0001f, 1000.0f, 1.0f, 42,
                                out_r.data(), out_i.data(), &t);
        auto t1 = std::chrono::high_resolution_clock::now();
        times_us[static_cast<size_t>(i)] =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_t = t;
    }

    double sum = std::accumulate(times_us.begin(), times_us.end(), 0.0);
    double mean = sum / static_cast<double>(n_samples);
    double sq_diff_sum = 0.0;
    for (double v : times_us) {
        double d = v - mean;
        sq_diff_sum += d * d;
    }
    double std_dev = (n_samples > 1)
        ? std::sqrt(sq_diff_sum / static_cast<double>(n_samples - 1))
        : 0.0;

    std::vector<double> sorted = times_us;
    std::sort(sorted.begin(), sorted.end());

    BenchResult r{};
    r.median_us = sorted[static_cast<size_t>(n_samples / 2)];
    r.q1_us     = sorted[static_cast<size_t>(n_samples / 4)];
    r.q3_us     = sorted[static_cast<size_t>((3 * n_samples) / 4)];
    r.mean_us   = mean;
    r.std_dev_us = std_dev;
    r.n_samples = n_samples;
    r.last_timings = last_t;
    return r;
}

int main(int argc, char** argv) {
    struct Config { const char* label; int beams; int rays; int freq; };

    const Config configs[] = {
        {"8b_16r_16f",      8,   16,  16},
        {"64b_100r_32f",   64,  100,  32},
        {"128b_200r_32f", 128,  200,  32},
        {"512b_399r_64f", 512,  399,  64},
        {"512b_399r_399f", 512, 399, 399},
    };

    const int n_configs = static_cast<int>(sizeof(configs) / sizeof(configs[0]));
    int n_samples = 20;
    const int n_warmup = 3;

    if (argc > 1) {
        int parsed = std::atoi(argv[1]);
        if (parsed > 0) n_samples = parsed;
    }

    printf("{\n");
    printf("  \"backend\": \"sycl\",\n");
    printf("  \"benchmarks\": [\n");

    bool first_written = false;
    for (int ci = 0; ci < n_configs; ci++) {
        const Config& cfg = configs[ci];

        auto depth   = make_depth(cfg.rays, cfg.beams);
        auto normals = make_normals(cfg.rays, cfg.beams);
        auto refl    = make_reflectivity(cfg.rays, cfg.beams);
        auto bc      = make_beam_corrector(cfg.beams);

        SonarSyclContext* ctx = sonar_sycl_create(cfg.beams, cfg.rays, cfg.freq, 1);
        if (!ctx) {
            fprintf(stderr, "[bench] SKIP %s (context creation failed)\n", cfg.label);
            continue;
        }

        auto result = run_bench(ctx, cfg.beams, cfg.freq, depth, normals,
                                refl, bc, n_samples, n_warmup);
        double fps = (result.median_us > 0.0) ? (1e6 / result.median_us) : 0.0;

        if (first_written) printf(",\n");
        first_written = true;

        printf("    {\n");
        printf("      \"id\": \"%s\",\n", cfg.label);
        printf("      \"group\": \"sonar_frame\",\n");
        printf("      \"full_id\": \"sonar_frame/total_frame/%s\",\n", cfg.label);
        printf("      \"samples\": %d,\n", result.n_samples);
        printf("      \"median_us\": %.3f,\n", result.median_us);
        printf("      \"q1_us\": %.3f,\n", result.q1_us);
        printf("      \"q3_us\": %.3f,\n", result.q3_us);
        printf("      \"mean_us\": %.3f,\n", result.mean_us);
        printf("      \"std_dev_us\": %.3f,\n", result.std_dev_us);
        printf("      \"throughput_fps\": %.3f,\n", fps);
        printf("      \"upload_us\": %lu,\n", static_cast<unsigned long>(result.last_timings.upload_us));
        printf("      \"scatter_us\": %lu,\n", static_cast<unsigned long>(result.last_timings.scatter_us));
        printf("      \"correction_us\": %lu,\n", static_cast<unsigned long>(result.last_timings.correction_us));
        printf("      \"dft_us\": %lu,\n", static_cast<unsigned long>(result.last_timings.dft_us));
        printf("      \"readback_us\": %lu,\n", static_cast<unsigned long>(result.last_timings.readback_us));
        printf("      \"total_us\": %lu\n", static_cast<unsigned long>(result.last_timings.total_us));
        printf("    }");

        fprintf(stderr, "[bench] %s: median %.1f us (mean %.1f, sd %.1f, IQR %.1f-%.1f)\n",
                cfg.label, result.median_us, result.mean_us, result.std_dev_us,
                result.q1_us, result.q3_us);

        sonar_sycl_destroy(ctx);
    }

    if (first_written) printf("\n");
    printf("  ]\n}\n");
    return 0;
}
