/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * C ABI for the SYCL multibeam sonar compute backend.
 */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SonarSyclContext SonarSyclContext;

typedef struct SonarSyclRunTimings
{
  uint64_t upload_us;
  uint64_t scatter_us;
  uint64_t beam_sum_us;
  uint64_t correction_us;
  uint64_t dft_us;
  uint64_t readback_us;
  uint64_t total_us;
} SonarSyclRunTimings;

/**
 * Create a SYCL compute context for the given sonar dimensions.
 * Returns NULL on invalid dimensions or device/allocation failure.
 */
SonarSyclContext* sonar_sycl_create(int n_beams, int n_rays,
                                    int n_freq, int ray_skips);

/**
 * Destroy a SYCL compute context and release device memory.
 */
void sonar_sycl_destroy(SonarSyclContext* ctx);

/**
 * Run one sonar frame.
 *
 * Input layouts:
 * - depth, reflectivity: row-major [n_rays * n_beams]
 * - normals:             row-major [n_rays * n_beams * 3] (xyz per ray)
 * - beam_corrector:      row-major [n_beams * n_beams], element [beam * n_beams + other]
 *
 * Output layouts:
 * - out_real, out_imag:  beam-major [n_beams * n_freq], element [beam * n_freq + freq]
 */
void sonar_sycl_run(
    SonarSyclContext*  ctx,
    const float*       depth,
    const float*       normals,
    const float*       reflectivity,
    const float*       beam_corrector,
    float              sound_speed,
    float              bandwidth,
    float              sonar_freq,
    float              source_level,
    float              attenuation,
    float              area_scaler,
    float              max_distance,
    float              beam_corrector_sum,
    uint32_t           frame_seed,
    float*             out_real,
    float*             out_imag
);

/**
 * Run one sonar frame and optionally populate per-stage timings.
 */
void sonar_sycl_run_profiled(
    SonarSyclContext*     ctx,
    const float*          depth,
    const float*          normals,
    const float*          reflectivity,
    const float*          beam_corrector,
    float                 sound_speed,
    float                 bandwidth,
    float                 sonar_freq,
    float                 source_level,
    float                 attenuation,
    float                 area_scaler,
    float                 max_distance,
    float                 beam_corrector_sum,
    uint32_t              frame_seed,
    float*                out_real,
    float*                out_imag,
    SonarSyclRunTimings*  timings_out
);

#ifdef __cplusplus
}
#endif
