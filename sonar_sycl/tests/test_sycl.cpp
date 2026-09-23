/*
 * Numerical verification tests for sonar_sycl against an independent CPU
 * reference (scatter + row-major beam correction + direct O(N^2) forward DFT).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sonar_sycl.h"

namespace {

constexpr double PI_D  = 3.14159265358979323846;
constexpr float TWO_PI = 2.0f * 3.14159265358979323846f;

struct HostRNG {
    uint32_t state;

    HostRNG(uint32_t seed, uint32_t seq) : state(0) {
        uint32_t s   = seed * 747796405u + 2891336453u;
        uint32_t inc = (seq << 1u) | 1u;
        state = s + inc;
        state = state * 747796405u + 2891336453u;
        state = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        state = (state >> 22u) ^ state;
    }

    float next_f32() {
        state = state * 747796405u + 2891336453u;
        uint32_t w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        w = (w >> 22u) ^ w;
        return static_cast<float>(w) / 4294967296.0f;
    }

    float rand_normal() {
        float u1 = next_f32() + 1e-10f;
        float u2 = next_f32();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(TWO_PI * u2);
    }
};

void cpu_reference(
    int n_beams, int n_rays, int n_freq, int ray_skips,
    const std::vector<float>& depth,
    const std::vector<float>& normals,
    const std::vector<float>& refl,
    const std::vector<float>& bc,
    float sound_speed, float bandwidth, float source_level,
    float attenuation, float area_scaler, float max_distance,
    float bc_sum, uint32_t seed,
    std::vector<double>& ref_re, std::vector<double>& ref_im)
{
    double delta_f = static_cast<double>(bandwidth) / static_cast<double>(n_freq);
    double src_term = std::sqrt(std::pow(10.0, static_cast<double>(source_level) / 10.0)) * 1e-6;
    double kw_base = 2.0 * PI_D / static_cast<double>(sound_speed);
    int n_rays_eff = n_rays / ray_skips;

    // Stage 1: scatter + reduce (beam-major: beam * n_freq + freq)
    std::vector<double> p_re(static_cast<size_t>(n_beams) * n_freq, 0.0);
    std::vector<double> p_im(static_cast<size_t>(n_beams) * n_freq, 0.0);
    for (int freq = 0; freq < n_freq; freq++) {
        double freq_hz = (n_freq % 2 == 0)
            ? delta_f * (-static_cast<double>(n_freq) + 2.0 * (freq + 1.0)) * 0.5
            : delta_f * (-static_cast<double>(n_freq - 1) + 2.0 * (freq + 1.0)) * 0.5;
        double kw = kw_base * freq_hz;
        for (int beam = 0; beam < n_beams; beam++) {
            double acc_re = 0.0, acc_im = 0.0;
            for (int ray = 0; ray < n_rays_eff; ray++) {
                int ray_full = ray * ray_skips;
                int flat = ray_full * n_beams + beam;
                float r  = depth[static_cast<size_t>(flat)];
                float nz = normals[static_cast<size_t>(flat) * 3 + 2];
                float rf = refl[static_cast<size_t>(flat)];
                if (r > 0.0f && r <= max_distance && rf > 0.0f) {
                    double nz_c = std::clamp(static_cast<double>(nz), -1.0, 1.0);
                    double lambert = std::sqrt(static_cast<double>(rf)) * std::cos(std::acos(nz_c));
                    double r_s = std::max(static_cast<double>(r), 0.01);
                    double prop = (1.0 / (r_s * r_s)) * std::exp(-2.0 * attenuation * r_s);
                    double area_sq = std::sqrt(r_s * static_cast<double>(area_scaler));

                    HostRNG rng(seed, static_cast<uint32_t>(flat));
                    double xi_z = rng.rand_normal();
                    double xi_y = rng.rand_normal();

                    double sc = 0.70710678 * src_term * prop * lambert * area_sq;
                    double amp_re = xi_z * sc;
                    double amp_im = xi_y * sc;

                    double phase = 2.0 * r_s * kw;
                    double c = std::cos(phase);
                    double s = std::sin(phase);
                    acc_re += amp_re * c - amp_im * s;
                    acc_im += amp_re * s + amp_im * c;
                }
            }
            p_re[static_cast<size_t>(beam) * n_freq + freq] = acc_re;
            p_im[static_cast<size_t>(beam) * n_freq + freq] = acc_im;
        }
    }

    // Stage 2: row-major beam correction
    double norm = (std::abs(bc_sum) > 1e-12f) ? (1.0 / static_cast<double>(bc_sum)) : 1.0;
    std::vector<double> cor_re(static_cast<size_t>(n_beams) * n_freq, 0.0);
    std::vector<double> cor_im(static_cast<size_t>(n_beams) * n_freq, 0.0);
    for (int beam = 0; beam < n_beams; beam++) {
        for (int freq = 0; freq < n_freq; freq++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < n_beams; k++) {
                double w = static_cast<double>(bc[static_cast<size_t>(beam) * n_beams + k]) * norm;
                sr += w * p_re[static_cast<size_t>(k) * n_freq + freq];
                si += w * p_im[static_cast<size_t>(k) * n_freq + freq];
            }
            cor_re[static_cast<size_t>(beam) * n_freq + freq] = sr;
            cor_im[static_cast<size_t>(beam) * n_freq + freq] = si;
        }
    }

    // Stage 3: direct O(N^2) forward DFT scaled by delta_f
    ref_re.assign(static_cast<size_t>(n_beams) * n_freq, 0.0);
    ref_im.assign(static_cast<size_t>(n_beams) * n_freq, 0.0);
    for (int beam = 0; beam < n_beams; beam++) {
        for (int k = 0; k < n_freq; k++) {
            double sr = 0.0, si = 0.0;
            for (int n = 0; n < n_freq; n++) {
                double angle = -2.0 * PI_D * static_cast<double>(n * k) / static_cast<double>(n_freq);
                double c = std::cos(angle);
                double s = std::sin(angle);
                double xr = cor_re[static_cast<size_t>(beam) * n_freq + n];
                double xi = cor_im[static_cast<size_t>(beam) * n_freq + n];
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            ref_re[static_cast<size_t>(beam) * n_freq + k] = sr * delta_f;
            ref_im[static_cast<size_t>(beam) * n_freq + k] = si * delta_f;
        }
    }
}

bool check_case(int n_beams, int n_rays, int n_freq, int ray_skips) {
    SonarSyclContext* ctx = sonar_sycl_create(n_beams, n_rays, n_freq, ray_skips);
    if (!ctx) {
        fprintf(stderr, "FAIL: sonar_sycl_create failed for %dx%dx%d (skip=%d)\n",
                n_beams, n_rays, n_freq, ray_skips);
        return false;
    }

    size_t total = static_cast<size_t>(n_rays) * n_beams;
    std::vector<float> depth(total), normals(total * 3, 0.0f), refl(total);
    for (int r = 0; r < n_rays; r++) {
        for (int b = 0; b < n_beams; b++) {
            size_t idx = static_cast<size_t>(r) * n_beams + b;
            depth[idx] = 8.0f + 0.35f * r + 0.17f * b;
            normals[idx * 3] = 0.1f;
            normals[idx * 3 + 1] = -0.1f;
            normals[idx * 3 + 2] = 0.95f - 0.02f * ((r + b) % 5);
            refl[idx] = 0.4f + 0.15f * ((r * 3 + b) % 4);
        }
    }

    std::vector<float> bc(static_cast<size_t>(n_beams) * n_beams, 0.0f);
    for (int b = 0; b < n_beams; b++) {
        for (int k = 0; k < n_beams; k++) {
            bc[static_cast<size_t>(b) * n_beams + k] =
                (b == k) ? 1.0f : (0.12f / (1.0f + std::abs(b - k)));
        }
    }

    std::vector<float> out_re(static_cast<size_t>(n_beams) * n_freq, 0.0f);
    std::vector<float> out_im(static_cast<size_t>(n_beams) * n_freq, 0.0f);
    SonarSyclRunTimings timings{};

    const float sound_speed = 1500.0f;
    const float bandwidth   = 29900.0f;
    const float sonar_freq  = 300000.0f;
    const float source_lvl  = 220.0f;
    const float attenuation = 0.001f;
    const float area_scaler = 0.0001f;
    const float max_dist    = 100.0f;
    const float bc_sum      = 1.25f;
    const uint32_t seed     = 1337u;

    sonar_sycl_run_profiled(ctx, depth.data(), normals.data(), refl.data(), bc.data(),
                            sound_speed, bandwidth, sonar_freq, source_lvl, attenuation,
                            area_scaler, max_dist, bc_sum, seed,
                            out_re.data(), out_im.data(), &timings);

    std::vector<double> ref_re, ref_im;
    cpu_reference(n_beams, n_rays, n_freq, ray_skips, depth, normals, refl, bc,
                  sound_speed, bandwidth, source_lvl, attenuation, area_scaler,
                  max_dist, bc_sum, seed, ref_re, ref_im);

    double max_ref = 0.0;
    double max_err = 0.0;
    for (size_t i = 0; i < out_re.size(); i++) {
        if (!std::isfinite(out_re[i]) || !std::isfinite(out_im[i])) {
            fprintf(stderr, "FAIL: non-finite output at %zu\n", i);
            sonar_sycl_destroy(ctx);
            return false;
        }
        max_ref = std::max(max_ref, std::hypot(ref_re[i], ref_im[i]));
        max_err = std::max(max_err, std::hypot(out_re[i] - ref_re[i], out_im[i] - ref_im[i]));
    }
    double rel_err = (max_ref > 0.0) ? (max_err / max_ref) : max_err;
    printf("[test_sycl] %dx%dx%d (skip=%d): rel_err=%.3e max_err=%.3e max_ref=%.3e\n",
           n_beams, n_rays, n_freq, ray_skips, rel_err, max_err, max_ref);

    sonar_sycl_destroy(ctx);
    if (max_ref <= 1e-6 || rel_err >= 1e-3) {
        fprintf(stderr, "FAIL: rel_err %.3e >= 1e-3\n", rel_err);
        return false;
    }
    return true;
}

bool check_invalid_inputs() {
    if (sonar_sycl_create(0, 8, 16, 1) != nullptr) return false;
    if (sonar_sycl_create(4, 8, 16, 0) != nullptr) return false;
    if (sonar_sycl_create(4, 8, 16, -1) != nullptr) return false;
    if (sonar_sycl_create(4, 2, 16, 4) != nullptr) return false;
    if (sonar_sycl_create(4, 8, 4096, 1) != nullptr) return false;

    // Verify null and invalid parameter handling does not crash and zeroes output.
    SonarSyclContext* ctx = sonar_sycl_create(2, 4, 8, 1);
    if (!ctx) return false;
    std::vector<float> depth(8, 10.0f), normals(24, 0.0f), refl(8, 1.0f), bc(4, 1.0f);
    std::vector<float> out_re(16, 99.0f), out_im(16, 99.0f);
    sonar_sycl_run(ctx, depth.data(), normals.data(), refl.data(), bc.data(),
                   -1500.0f, 1000.0f, 300000.0f, 220.0f, 0.001f, 0.0001f,
                   100.0f, 1.0f, 1, out_re.data(), out_im.data());
    for (float v : out_re) if (v != 0.0f) { sonar_sycl_destroy(ctx); return false; }
    for (float v : out_im) if (v != 0.0f) { sonar_sycl_destroy(ctx); return false; }
    sonar_sycl_destroy(ctx);
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= check_case(4, 8, 16, 1);
    ok &= check_case(4, 10, 13, 2);
    ok &= check_case(2, 4, 399, 1);
    ok &= check_case(2, 4, 1, 1);
    ok &= check_invalid_inputs();

    if (!ok) {
        fprintf(stderr, "[test_sycl] FAILED\n");
        return 1;
    }
    printf("[test_sycl] ALL PASSED\n");
    return 0;
}
