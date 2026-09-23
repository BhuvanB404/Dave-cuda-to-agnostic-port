/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * SYCL implementation of the DAVE multibeam sonar compute pipeline:
 *   1. Fused scatter + ray reduction into beam-major [nBeams * nFreq]
 *   2. Tiled GEMM for beam-pattern correction (row-major beam_corrector)
 *   3. Bluestein arbitrary-length forward DFT scaled by delta_f
 *   4. Device-to-host readback
 */

#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

#include "sonar_sycl.h"

static constexpr double PI_D  = 3.14159265358979323846;
static constexpr float PI     = 3.14159265358979323846f;
static constexpr float TWO_PI = 2.0f * PI;
static constexpr int WG       = 256;
static constexpr int GEMM_T   = 16;

static inline int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

static inline int log2i(int n) {
    int r = 0;
    while (n >>= 1) r++;
    return r;
}

static inline uint32_t bit_reverse(uint32_t x, int bits) {
    uint32_t r = 0;
    for (int i = 0; i < bits; i++) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

static void cpu_fft_radix2_f64(double* re, double* im, int n, bool inverse) {
    int bits = log2i(n);
    for (int i = 0; i < n; i++) {
        int j = static_cast<int>(bit_reverse(static_cast<uint32_t>(i), bits));
        if (j > i) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    double sign = inverse ? 1.0 : -1.0;
    for (int stage = 0; stage < bits; stage++) {
        int half = 1 << stage;
        int full = half << 1;
        for (int k = 0; k < n; k += full) {
            for (int j = 0; j < half; j++) {
                double angle = sign * PI_D * static_cast<double>(j) / static_cast<double>(half);
                double wr = std::cos(angle);
                double wi = std::sin(angle);
                int a = k + j;
                int b = k + j + half;
                double tr = re[b] * wr - im[b] * wi;
                double ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / static_cast<double>(n);
        for (int i = 0; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

struct DeviceRNG {
    uint32_t state;

    DeviceRNG(uint32_t seed, uint32_t seq) : state(0) {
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
        return sycl::sqrt(-2.0f * sycl::log(u1)) * sycl::cos(TWO_PI * u2);
    }
};

struct SonarSyclContext {
    sycl::queue q;

    int nBeams = 0;
    int nRays = 0;
    int nFreq = 0;
    int raySkips = 0;
    int nRaysEff = 0;
    int fftM = 0;
    int fftBits = 0;

    float *d_depth = nullptr, *d_normals = nullptr, *d_reflect = nullptr;
    float *d_bc = nullptr;

    float *d_beam_re = nullptr, *d_beam_im = nullptr;
    float *d_cor_re  = nullptr, *d_cor_im  = nullptr;

    float *d_fft_re = nullptr, *d_fft_im = nullptr;
    float *d_cc_re  = nullptr, *d_cc_im  = nullptr;
    float *d_cf_re  = nullptr, *d_cf_im  = nullptr;
    float *d_tw_re  = nullptr, *d_tw_im  = nullptr;

    std::vector<float> h_bc_norm;
};

static sycl::queue make_queue() {
    auto platforms = sycl::platform::get_platforms();
    for (auto& plat : platforms) {
        for (auto& dev : plat.get_devices(sycl::info::device_type::gpu)) {
            return sycl::queue(dev, sycl::property_list{
                sycl::property::queue::in_order{}});
        }
    }
    for (auto& plat : platforms) {
        auto devs = plat.get_devices();
        if (!devs.empty()) {
            return sycl::queue(devs[0], sycl::property_list{
                sycl::property::queue::in_order{}});
        }
    }
    return sycl::queue{sycl::default_selector_v,
                       sycl::property_list{sycl::property::queue::in_order{}}};
}

template <typename T>
static T* dev_alloc(sycl::queue& q, size_t n) {
    return sycl::malloc_device<T>(n, q);
}

static void dev_free(sycl::queue& q, void* p) {
    if (p) sycl::free(p, q);
}

extern "C" SonarSyclContext* sonar_sycl_create(
    int nBeams, int nRays, int nFreq, int raySkips)
{
    if (nBeams <= 0 || nRays <= 0 || nFreq <= 0 || raySkips <= 0) {
        fprintf(stderr, "[sonar_sycl] Invalid dimensions\n");
        return nullptr;
    }
    if (nRays < raySkips) {
        fprintf(stderr, "[sonar_sycl] n_rays (%d) must be >= ray_skips (%d)\n",
                nRays, raySkips);
        return nullptr;
    }

    SonarSyclContext* ctx = nullptr;
    try {
        ctx = new SonarSyclContext();
        ctx->q        = make_queue();
        ctx->nBeams   = nBeams;
        ctx->nRays    = nRays;
        ctx->nFreq    = nFreq;
        ctx->raySkips = raySkips;
        ctx->nRaysEff = nRays / raySkips;
        ctx->fftM     = std::max(2, next_pow2(2 * nFreq - 1));
        ctx->fftBits  = log2i(ctx->fftM);

        auto dev = ctx->q.get_device();
        size_t local_mem = dev.get_info<sycl::info::device::local_mem_size>();
        size_t needed_local = static_cast<size_t>(ctx->fftM) * 2 * sizeof(float);
        if (ctx->fftBits > 12 || needed_local > local_mem) {
            fprintf(stderr, "[sonar_sycl] fftM=%d exceeds local memory limit (%zu > %zu)\n",
                    ctx->fftM, needed_local, local_mem);
            delete ctx;
            return nullptr;
        }

        auto& q = ctx->q;
        size_t img  = static_cast<size_t>(nRays) * nBeams;
        size_t bc   = static_cast<size_t>(nBeams) * nBeams;
        size_t beam = static_cast<size_t>(nBeams) * nFreq;
        size_t fft  = static_cast<size_t>(nBeams) * ctx->fftM;
        size_t half = static_cast<size_t>(ctx->fftM / 2);

        ctx->h_bc_norm.resize(bc);

        ctx->d_depth   = dev_alloc<float>(q, img);
        ctx->d_normals = dev_alloc<float>(q, img * 3);
        ctx->d_reflect = dev_alloc<float>(q, img);
        ctx->d_bc      = dev_alloc<float>(q, bc);

        ctx->d_beam_re = dev_alloc<float>(q, beam);
        ctx->d_beam_im = dev_alloc<float>(q, beam);
        ctx->d_cor_re  = dev_alloc<float>(q, beam);
        ctx->d_cor_im  = dev_alloc<float>(q, beam);

        ctx->d_fft_re  = dev_alloc<float>(q, fft);
        ctx->d_fft_im  = dev_alloc<float>(q, fft);
        ctx->d_cc_re   = dev_alloc<float>(q, static_cast<size_t>(nFreq));
        ctx->d_cc_im   = dev_alloc<float>(q, static_cast<size_t>(nFreq));
        ctx->d_cf_re   = dev_alloc<float>(q, static_cast<size_t>(ctx->fftM));
        ctx->d_cf_im   = dev_alloc<float>(q, static_cast<size_t>(ctx->fftM));
        ctx->d_tw_re   = dev_alloc<float>(q, half);
        ctx->d_tw_im   = dev_alloc<float>(q, half);

        if (!ctx->d_depth || !ctx->d_normals || !ctx->d_reflect || !ctx->d_bc ||
            !ctx->d_beam_re || !ctx->d_beam_im || !ctx->d_cor_re || !ctx->d_cor_im ||
            !ctx->d_fft_re || !ctx->d_fft_im || !ctx->d_cc_re || !ctx->d_cc_im ||
            !ctx->d_cf_re || !ctx->d_cf_im || !ctx->d_tw_re || !ctx->d_tw_im) {
            fprintf(stderr, "[sonar_sycl] Device memory allocation failed\n");
            sonar_sycl_destroy(ctx);
            return nullptr;
        }

        // Precompute Bluestein chirp and twiddles in double precision with modular
        // angle reduction so large nFreq retains full float accuracy.
        int M = ctx->fftM;
        uint64_t period = static_cast<uint64_t>(2) * static_cast<uint64_t>(nFreq);
        std::vector<float> cc_re(nFreq), cc_im(nFreq);
        std::vector<double> cp_re_d(M, 0.0), cp_im_d(M, 0.0);

        for (int n = 0; n < nFreq; n++) {
            uint64_t rem = (static_cast<uint64_t>(n) * static_cast<uint64_t>(n)) % period;
            double ang = PI_D * static_cast<double>(rem) / static_cast<double>(nFreq);
            double c = std::cos(ang);
            double s = std::sin(ang);
            cc_re[n]   = static_cast<float>(c);
            cc_im[n]   = static_cast<float>(-s);
            cp_re_d[n] = c;
            cp_im_d[n] = s;
        }
        for (int k = 1; k < nFreq; k++) {
            int idx = M - k;
            cp_re_d[idx] = cp_re_d[k];
            cp_im_d[idx] = cp_im_d[k];
        }

        cpu_fft_radix2_f64(cp_re_d.data(), cp_im_d.data(), M, false);
        std::vector<float> cp_re(M), cp_im(M);
        for (int i = 0; i < M; i++) {
            cp_re[i] = static_cast<float>(cp_re_d[i]);
            cp_im[i] = static_cast<float>(cp_im_d[i]);
        }

        std::vector<float> tw_re(half), tw_im(half);
        for (size_t k = 0; k < half; k++) {
            double ang = -2.0 * PI_D * static_cast<double>(k) / static_cast<double>(M);
            tw_re[k] = static_cast<float>(std::cos(ang));
            tw_im[k] = static_cast<float>(std::sin(ang));
        }

        q.memcpy(ctx->d_cc_re, cc_re.data(), static_cast<size_t>(nFreq) * sizeof(float));
        q.memcpy(ctx->d_cc_im, cc_im.data(), static_cast<size_t>(nFreq) * sizeof(float));
        q.memcpy(ctx->d_cf_re, cp_re.data(), static_cast<size_t>(M) * sizeof(float));
        q.memcpy(ctx->d_cf_im, cp_im.data(), static_cast<size_t>(M) * sizeof(float));
        q.memcpy(ctx->d_tw_re, tw_re.data(), half * sizeof(float));
        q.memcpy(ctx->d_tw_im, tw_im.data(), half * sizeof(float));
        q.wait();

        fprintf(stderr, "[sonar_sycl] Created context: %d beams, %d rays (%d eff), "
                "%d freq, fftM=%d on %s\n",
                nBeams, nRays, ctx->nRaysEff, nFreq, M,
                dev.get_info<sycl::info::device::name>().c_str());
        return ctx;
    } catch (const std::exception& e) {
        fprintf(stderr, "[sonar_sycl] create failed: %s\n", e.what());
        sonar_sycl_destroy(ctx);
        return nullptr;
    }
}

extern "C" void sonar_sycl_destroy(SonarSyclContext* ctx) {
    if (!ctx) return;
    try {
        auto& q = ctx->q;
        dev_free(q, ctx->d_depth);   dev_free(q, ctx->d_normals);
        dev_free(q, ctx->d_reflect); dev_free(q, ctx->d_bc);
        dev_free(q, ctx->d_beam_re); dev_free(q, ctx->d_beam_im);
        dev_free(q, ctx->d_cor_re);  dev_free(q, ctx->d_cor_im);
        dev_free(q, ctx->d_fft_re);  dev_free(q, ctx->d_fft_im);
        dev_free(q, ctx->d_cc_re);   dev_free(q, ctx->d_cc_im);
        dev_free(q, ctx->d_cf_re);   dev_free(q, ctx->d_cf_im);
        dev_free(q, ctx->d_tw_re);   dev_free(q, ctx->d_tw_im);
    } catch (const std::exception& e) {
        fprintf(stderr, "[sonar_sycl] destroy warning: %s\n", e.what());
    }
    delete ctx;
}

extern "C" void sonar_sycl_run_profiled(
    SonarSyclContext*  ctx,
    const float* h_depth, const float* h_normals, const float* h_reflect,
    const float* h_bc_raw,
    float soundSpeed, float bandwidth, float /*sonarFreq*/,
    float sourceLevel, float attenuation, float areaScaler,
    float maxDistance, float bcSum, uint32_t frameSeed,
    float* out_real, float* out_imag,
    SonarSyclRunTimings* timings_out)
{
    if (!ctx || !h_depth || !h_normals || !h_reflect || !h_bc_raw ||
        !out_real || !out_imag || out_real == out_imag) {
        fprintf(stderr, "[sonar_sycl] Invalid or aliased pointer passed\n");
        if (timings_out) *timings_out = SonarSyclRunTimings{};
        return;
    }

    const size_t out_elems = static_cast<size_t>(ctx->nBeams) * static_cast<size_t>(ctx->nFreq);
    if (!std::isfinite(soundSpeed) || soundSpeed <= 0.0f ||
        !std::isfinite(bandwidth) || bandwidth <= 0.0f ||
        !std::isfinite(sourceLevel) || !std::isfinite(attenuation) ||
        !std::isfinite(areaScaler) || areaScaler < 0.0f ||
        !std::isfinite(maxDistance) || maxDistance <= 0.0f ||
        !std::isfinite(bcSum)) {
        fprintf(stderr, "[sonar_sycl] Invalid acoustic parameters\n");
        std::memset(out_real, 0, out_elems * sizeof(float));
        std::memset(out_imag, 0, out_elems * sizeof(float));
        if (timings_out) *timings_out = SonarSyclRunTimings{};
        return;
    }

    try {
        using clk = std::chrono::high_resolution_clock;
        auto t_total = clk::now();
        SonarSyclRunTimings t{};
        auto& q = ctx->q;
        const int NB = ctx->nBeams, NR = ctx->nRays, NF = ctx->nFreq;
        const int NR_EFF = ctx->nRaysEff, RS = ctx->raySkips;
        const int M = ctx->fftM, Mbits = ctx->fftBits;

        float delta_f = bandwidth / static_cast<float>(NF);
        float pref    = 1e-6f;
        float srcTerm = std::sqrt(std::pow(10.0f, sourceLevel / 10.0f)) * pref;
        float kw_base = TWO_PI / soundSpeed;

        // Upload inputs and normalized beam corrector
        {
            auto tx = clk::now();
            size_t img_b  = static_cast<size_t>(NR) * NB * sizeof(float);
            size_t img3_b = img_b * 3;
            q.memcpy(ctx->d_depth,   h_depth,   img_b);
            q.memcpy(ctx->d_normals, h_normals, img3_b);
            q.memcpy(ctx->d_reflect, h_reflect, img_b);

            float inv_sum = (std::abs(bcSum) > 1e-12f) ? (1.0f / bcSum) : 1.0f;
            const size_t bc_count = static_cast<size_t>(NB) * NB;
            for (size_t i = 0; i < bc_count; i++) {
                ctx->h_bc_norm[i] = h_bc_raw[i] * inv_sum;
            }
            q.memcpy(ctx->d_bc, ctx->h_bc_norm.data(), bc_count * sizeof(float));
            q.wait();
            t.upload_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tx).count());
        }

        // Stage 1: Fused scatter + ray reduction -> beam-major [NB * NF]
        {
            auto ts = clk::now();
            sycl::range<2> gws(static_cast<size_t>(NF) * WG, static_cast<size_t>(NB));
            sycl::range<2> lws(WG, 1);

            float* d_depth   = ctx->d_depth;
            float* d_normals = ctx->d_normals;
            float* d_reflect = ctx->d_reflect;
            float* d_out_re  = ctx->d_beam_re;
            float* d_out_im  = ctx->d_beam_im;

            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sh_re(sycl::range<1>(WG), h);
                sycl::local_accessor<float, 1> sh_im(sycl::range<1>(WG), h);

                h.parallel_for(sycl::nd_range<2>(gws, lws),
                    [=](sycl::nd_item<2> it) {
                        int freq = static_cast<int>(it.get_global_id(0) / WG);
                        int beam = static_cast<int>(it.get_global_id(1));
                        int tid  = static_cast<int>(it.get_local_id(0));

                        if (static_cast<uint32_t>(freq) >= static_cast<uint32_t>(NF) ||
                            static_cast<uint32_t>(beam) >= static_cast<uint32_t>(NB)) {
                            return;
                        }

                        float freq_hz;
                        if (NF % 2 == 0)
                            freq_hz = delta_f * (-static_cast<float>(NF) + 2.0f * (static_cast<float>(freq) + 1.0f)) * 0.5f;
                        else
                            freq_hz = delta_f * (-static_cast<float>(NF - 1) + 2.0f * (static_cast<float>(freq) + 1.0f)) * 0.5f;

                        float kw = kw_base * freq_hz;
                        float acc_re = 0.0f;
                        float acc_im = 0.0f;

                        for (int ray = tid; ray < NR_EFF; ray += WG) {
                            int ray_full = ray * RS;
                            if (ray_full >= NR) continue;

                            int flat = ray_full * NB + beam;
                            float r  = d_depth[flat];
                            float nz = d_normals[flat * 3 + 2];
                            float rf = d_reflect[flat];

                            if (r > 0.0f && r <= maxDistance && rf > 0.0f) {
                                float incidence  = sycl::acos(sycl::clamp(nz, -1.0f, 1.0f));
                                float lambert_sq = sycl::sqrt(rf) * sycl::cos(incidence);
                                float r_s        = sycl::fmax(r, 0.01f);
                                float prop       = (1.0f / (r_s * r_s)) *
                                                   sycl::exp(-2.0f * attenuation * r_s);
                                float area_sq    = sycl::sqrt(r_s * areaScaler);

                                DeviceRNG rng(frameSeed, static_cast<uint32_t>(flat));
                                float xi_z = rng.rand_normal();
                                float xi_y = rng.rand_normal();

                                float inv_sq2 = 0.70710678f;
                                float sc      = inv_sq2 * srcTerm * prop * lambert_sq * area_sq;
                                float amp_re  = xi_z * sc;
                                float amp_im  = xi_y * sc;

                                float phase = 2.0f * r_s * kw;
                                float c = sycl::cos(phase);
                                float s = sycl::sin(phase);

                                acc_re += amp_re * c - amp_im * s;
                                acc_im += amp_re * s + amp_im * c;
                            }
                        }

                        sh_re[tid] = acc_re;
                        sh_im[tid] = acc_im;
                        sycl::group_barrier(it.get_group());

                        for (int s = WG / 2; s > 0; s >>= 1) {
                            if (tid < s) {
                                sh_re[tid] += sh_re[tid + s];
                                sh_im[tid] += sh_im[tid + s];
                            }
                            sycl::group_barrier(it.get_group());
                        }

                        if (tid == 0) {
                            d_out_re[static_cast<size_t>(beam) * NF + freq] = sh_re[0];
                            d_out_im[static_cast<size_t>(beam) * NF + freq] = sh_im[0];
                        }
                    });
            });
            q.wait();
            t.scatter_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - ts).count());
            t.beam_sum_us = 1;
        }

        // Stage 2: Tiled GEMM: cor[beam][f] = sum_k BC[beam][k] * beam[k][f]
        {
            auto tg = clk::now();
            sycl::range<2> gws(
                ((static_cast<size_t>(NF) + GEMM_T - 1) / GEMM_T) * GEMM_T,
                ((static_cast<size_t>(NB) + GEMM_T - 1) / GEMM_T) * GEMM_T);
            sycl::range<2> lws(GEMM_T, GEMM_T);

            float* A    = ctx->d_bc;
            float* B_re = ctx->d_beam_re;
            float* B_im = ctx->d_beam_im;
            float* C_re = ctx->d_cor_re;
            float* C_im = ctx->d_cor_im;

            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> tileA(sycl::range<1>(GEMM_T * GEMM_T), h);
                sycl::local_accessor<float, 1> tileB_re(sycl::range<1>(GEMM_T * GEMM_T), h);
                sycl::local_accessor<float, 1> tileB_im(sycl::range<1>(GEMM_T * GEMM_T), h);

                h.parallel_for(sycl::nd_range<2>(gws, lws),
                    [=](sycl::nd_item<2> it) {
                        int row = static_cast<int>(it.get_global_id(1));
                        int col = static_cast<int>(it.get_global_id(0));
                        int lr  = static_cast<int>(it.get_local_id(1));
                        int lc  = static_cast<int>(it.get_local_id(0));

                        float sum_re = 0.0f;
                        float sum_im = 0.0f;
                        int tiles = (NB + GEMM_T - 1) / GEMM_T;

                        for (int ti = 0; ti < tiles; ti++) {
                            int a_col = ti * GEMM_T + lc;
                            if (row < NB && a_col < NB)
                                tileA[lr * GEMM_T + lc] = A[static_cast<size_t>(row) * NB + a_col];
                            else
                                tileA[lr * GEMM_T + lc] = 0.0f;

                            int b_row = ti * GEMM_T + lr;
                            if (b_row < NB && col < NF) {
                                tileB_re[lr * GEMM_T + lc] = B_re[static_cast<size_t>(b_row) * NF + col];
                                tileB_im[lr * GEMM_T + lc] = B_im[static_cast<size_t>(b_row) * NF + col];
                            } else {
                                tileB_re[lr * GEMM_T + lc] = 0.0f;
                                tileB_im[lr * GEMM_T + lc] = 0.0f;
                            }

                            sycl::group_barrier(it.get_group());

                            for (int k = 0; k < GEMM_T; k++) {
                                float a = tileA[lr * GEMM_T + k];
                                sum_re += a * tileB_re[k * GEMM_T + lc];
                                sum_im += a * tileB_im[k * GEMM_T + lc];
                            }
                            sycl::group_barrier(it.get_group());
                        }

                        if (row < NB && col < NF) {
                            C_re[static_cast<size_t>(row) * NF + col] = sum_re;
                            C_im[static_cast<size_t>(row) * NF + col] = sum_im;
                        }
                    });
            });
            q.wait();
            t.correction_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tg).count());
        }

        // Stage 3: Bluestein forward DFT
        {
            auto tf = clk::now();
            float* d_cor_re = ctx->d_cor_re;
            float* d_cor_im = ctx->d_cor_im;
            float* d_fft_re = ctx->d_fft_re;
            float* d_fft_im = ctx->d_fft_im;
            float* d_cc_re  = ctx->d_cc_re;
            float* d_cc_im  = ctx->d_cc_im;
            float* d_cf_re  = ctx->d_cf_re;
            float* d_cf_im  = ctx->d_cf_im;
            float* d_tw_re  = ctx->d_tw_re;
            float* d_tw_im  = ctx->d_tw_im;
            float* d_out_re = ctx->d_beam_re;
            float* d_out_im = ctx->d_beam_im;

            // 3a: Prepare a = cor * conj(chirp), zero-padded to M
            {
                size_t total = static_cast<size_t>(NB) * M;
                size_t gws_a = ((total + WG - 1) / WG) * WG;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(gws_a, WG),
                        [=](sycl::nd_item<1> it) {
                            size_t gid = it.get_global_id(0);
                            if (gid >= total) return;
                            int beam = static_cast<int>(gid / static_cast<size_t>(M));
                            int idx  = static_cast<int>(gid % static_cast<size_t>(M));

                            if (idx < NF) {
                                size_t in_off = static_cast<size_t>(beam) * NF + idx;
                                float x_re = d_cor_re[in_off];
                                float x_im = d_cor_im[in_off];
                                float c_re = d_cc_re[idx];
                                float c_im = d_cc_im[idx];
                                d_fft_re[gid] = x_re * c_re - x_im * c_im;
                                d_fft_im[gid] = x_re * c_im + x_im * c_re;
                            } else {
                                d_fft_re[gid] = 0.0f;
                                d_fft_im[gid] = 0.0f;
                            }
                        });
                });
            }

            // 3b + 3c + 3d: Forward FFT -> pointwise multiply by chirp FFT -> Inverse FFT
            {
                sycl::range<2> gws_fft(static_cast<size_t>(NB) * WG, 1);
                sycl::range<2> lws_fft(WG, 1);

                auto fft_kernel = [&](bool inverse) {
                    q.submit([&](sycl::handler& h) {
                        sycl::local_accessor<float, 1> sh_re(sycl::range<1>(static_cast<size_t>(M)), h);
                        sycl::local_accessor<float, 1> sh_im(sycl::range<1>(static_cast<size_t>(M)), h);

                        h.parallel_for(sycl::nd_range<2>(gws_fft, lws_fft),
                            [=](sycl::nd_item<2> it) {
                                int beam_id = static_cast<int>(it.get_global_id(0) / WG);
                                int tid     = static_cast<int>(it.get_local_id(0));
                                size_t base = static_cast<size_t>(beam_id) * M;
                                int bits    = Mbits;
                                int half_m  = M / 2;

                                for (int i = tid; i < M; i += WG) {
                                    int j = static_cast<int>(bit_reverse(static_cast<uint32_t>(i), bits));
                                    sh_re[j] = d_fft_re[base + i];
                                    sh_im[j] = d_fft_im[base + i];
                                }
                                sycl::group_barrier(it.get_group());

                                // d_tw_im already stores sin(-2*pi*k/M), so negate on inverse only.
                                float sign = inverse ? -1.0f : 1.0f;

                                for (int stage = 0; stage < bits; stage++) {
                                    int half = 1 << stage;
                                    int full = half << 1;

                                    for (int p = tid; p < half_m; p += WG) {
                                        int group  = p / half;
                                        int pair   = p % half;
                                        int i      = group * full + pair;
                                        int j      = i + half;
                                        int tw_idx = pair * (M / full);

                                        float tw_r = d_tw_re[tw_idx];
                                        float tw_i = d_tw_im[tw_idx] * sign;

                                        float a_r = sh_re[i], a_i = sh_im[i];
                                        float b_r = sh_re[j], b_i = sh_im[j];
                                        float tr  = b_r * tw_r - b_i * tw_i;
                                        float ti  = b_r * tw_i + b_i * tw_r;

                                        sh_re[i] = a_r + tr;
                                        sh_im[i] = a_i + ti;
                                        sh_re[j] = a_r - tr;
                                        sh_im[j] = a_i - ti;
                                    }
                                    sycl::group_barrier(it.get_group());
                                }

                                if (inverse) {
                                    float inv_n = 1.0f / static_cast<float>(M);
                                    for (int i = tid; i < M; i += WG) {
                                        sh_re[i] *= inv_n;
                                        sh_im[i] *= inv_n;
                                    }
                                    sycl::group_barrier(it.get_group());
                                }

                                for (int i = tid; i < M; i += WG) {
                                    d_fft_re[base + i] = sh_re[i];
                                    d_fft_im[base + i] = sh_im[i];
                                }
                            });
                    });
                };

                fft_kernel(false);

                {
                    size_t total = static_cast<size_t>(NB) * M;
                    size_t gws_p = ((total + WG - 1) / WG) * WG;
                    q.submit([&](sycl::handler& h) {
                        h.parallel_for(sycl::nd_range<1>(gws_p, WG),
                            [=](sycl::nd_item<1> it) {
                                size_t gid = it.get_global_id(0);
                                if (gid >= total) return;
                                float a_r = d_fft_re[gid];
                                float a_i = d_fft_im[gid];
                                size_t b_idx = gid % static_cast<size_t>(M);
                                float b_r = d_cf_re[b_idx];
                                float b_i = d_cf_im[b_idx];
                                d_fft_re[gid] = a_r * b_r - a_i * b_i;
                                d_fft_im[gid] = a_r * b_i + a_i * b_r;
                            });
                    });
                }

                fft_kernel(true);
            }

            // 3e: Finalize: out = result * conj(chirp) * delta_f
            {
                size_t total = static_cast<size_t>(NB) * NF;
                size_t gws_f = ((total + WG - 1) / WG) * WG;
                q.submit([&](sycl::handler& h) {
                    h.parallel_for(sycl::nd_range<1>(gws_f, WG),
                        [=](sycl::nd_item<1> it) {
                            size_t gid = it.get_global_id(0);
                            if (gid >= total) return;
                            int beam = static_cast<int>(gid / static_cast<size_t>(NF));
                            int k    = static_cast<int>(gid % static_cast<size_t>(NF));

                            size_t c_off = static_cast<size_t>(beam) * M + k;
                            float c_r  = d_fft_re[c_off];
                            float c_i  = d_fft_im[c_off];
                            float cc_r = d_cc_re[k];
                            float cc_i = d_cc_im[k];

                            d_out_re[gid] = (c_r * cc_r - c_i * cc_i) * delta_f;
                            d_out_im[gid] = (c_r * cc_i + c_i * cc_r) * delta_f;
                        });
                });
            }
            q.wait();
            t.dft_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tf).count());
        }

        // Readback
        {
            auto tr = clk::now();
            size_t beam_bytes = out_elems * sizeof(float);
            q.memcpy(out_real, ctx->d_beam_re, beam_bytes);
            q.memcpy(out_imag, ctx->d_beam_im, beam_bytes);
            q.wait();
            t.readback_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tr).count());
        }

        t.total_us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t_total).count());

        if (timings_out) *timings_out = t;
    } catch (const std::exception& e) {
        fprintf(stderr, "[sonar_sycl] run failed: %s\n", e.what());
        std::memset(out_real, 0, out_elems * sizeof(float));
        std::memset(out_imag, 0, out_elems * sizeof(float));
        if (timings_out) *timings_out = SonarSyclRunTimings{};
    }
}

extern "C" void sonar_sycl_run(
    SonarSyclContext* ctx, const float* depth, const float* normals,
    const float* reflectivity, const float* bc,
    float soundSpeed, float bandwidth, float sonarFreq,
    float sourceLevel, float attenuation, float areaScaler,
    float maxDistance, float bcSum, uint32_t seed,
    float* out_real, float* out_imag)
{
    sonar_sycl_run_profiled(ctx, depth, normals, reflectivity, bc,
        soundSpeed, bandwidth, sonarFreq, sourceLevel, attenuation,
        areaScaler, maxDistance, bcSum, seed, out_real, out_imag, nullptr);
}
