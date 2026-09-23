#include "sonar_calculation_sycl.hh"

#include <algorithm>
#include <ctime>
#include <iostream>
#include <mutex>
#include <vector>

#include "sonar_sycl.h"

namespace NpsGazeboSonar
{
namespace
{
std::mutex gCtxMutex;
SonarSyclContext * gCtx{nullptr};
int gCtxBeams{0};
int gCtxRays{0};
int gCtxFreq{0};
int gCtxRaySkips{0};

bool PrepareContiguousFloatMat(
  const cv::Mat & src, int expectedType, int expectedRows, int expectedCols, cv::Mat & dst)
{
  if (src.type() != expectedType || src.rows != expectedRows || src.cols != expectedCols) {
    return false;
  }
  dst = src.isContinuous() ? src : src.clone();
  return !dst.empty();
}

bool EnsureContext(int nBeams, int nRays, int nFreq, int raySkips)
{
  if (gCtx != nullptr && gCtxBeams == nBeams && gCtxRays == nRays && gCtxFreq == nFreq &&
      gCtxRaySkips == raySkips)
  {
    return true;
  }

  if (gCtx != nullptr) {
    sonar_sycl_destroy(gCtx);
    gCtx = nullptr;
  }

  gCtx = sonar_sycl_create(nBeams, nRays, nFreq, raySkips);
  if (gCtx == nullptr) {
    return false;
  }

  gCtxBeams = nBeams;
  gCtxRays = nRays;
  gCtxFreq = nFreq;
  gCtxRaySkips = raySkips;
  return true;
}
}  // namespace

CArray2D sonar_calculation_wrapper(
  const cv::Mat & depth_image, const cv::Mat & normal_image, double, double, double, double, double,
  double, double _ray_azimuthAngleWidth, float *, double _ray_elevationAngleWidth, double _soundSpeed,
  double _maxDistance, double _sourceLevel, int _nBeams, int _nRays, int _raySkips, double _sonarFreq,
  double _bandwidth, int _nFreq, const cv::Mat & reflectivity_image, double _attenuation, float *,
  float ** _beamCorrector, float _beamCorrectorSum, bool _debugFlag, bool _blazingFlag)
{
  if (_nBeams <= 0 || _nRays <= 0 || _nFreq <= 0) {
    return CArray2D();
  }

  CArray2D out(static_cast<size_t>(_nBeams));
  for (int b = 0; b < _nBeams; ++b) {
    out[static_cast<size_t>(b)] = CArray(static_cast<size_t>(_nFreq));
    for (int f = 0; f < _nFreq; ++f) {
      out[static_cast<size_t>(b)][static_cast<size_t>(f)] = Complex(0.0f, 0.0f);
    }
  }

  cv::Mat depthCont, normalCont, reflectCont;
  if (!PrepareContiguousFloatMat(depth_image, CV_32FC1, _nRays, _nBeams, depthCont) ||
      !PrepareContiguousFloatMat(normal_image, CV_32FC3, _nRays, _nBeams, normalCont) ||
      !PrepareContiguousFloatMat(reflectivity_image, CV_32FC1, _nRays, _nBeams, reflectCont) ||
      _beamCorrector == nullptr)
  {
    return out;
  }

  std::vector<float> beamCorrectorLin(static_cast<size_t>(_nBeams) * static_cast<size_t>(_nBeams), 0.0f);
  for (int i = 0; i < _nBeams; ++i) {
    if (_beamCorrector[i] == nullptr) {
      return out;
    }
    for (int j = 0; j < _nBeams; ++j) {
      beamCorrectorLin[static_cast<size_t>(i) * static_cast<size_t>(_nBeams) + static_cast<size_t>(j)] =
        _beamCorrector[i][j];
    }
  }

  std::vector<float> outReal(static_cast<size_t>(_nBeams) * static_cast<size_t>(_nFreq), 0.0f);
  std::vector<float> outImag(static_cast<size_t>(_nBeams) * static_cast<size_t>(_nFreq), 0.0f);

  const float areaScaler = static_cast<float>(_ray_azimuthAngleWidth * _ray_elevationAngleWidth);
  const int raySkips = std::max(1, _raySkips);

  {
    std::lock_guard<std::mutex> lock(gCtxMutex);
    if (!EnsureContext(_nBeams, _nRays, _nFreq, raySkips)) {
      return out;
    }

    uint32_t frameSeed = _blazingFlag ? static_cast<uint32_t>(std::time(nullptr)) : 1234u;
    SonarSyclRunTimings timings{};
    sonar_sycl_run_profiled(
      gCtx,
      depthCont.ptr<float>(0),
      normalCont.ptr<float>(0),
      reflectCont.ptr<float>(0),
      beamCorrectorLin.data(),
      static_cast<float>(_soundSpeed),
      static_cast<float>(_bandwidth),
      static_cast<float>(_sonarFreq),
      static_cast<float>(_sourceLevel),
      static_cast<float>(_attenuation),
      areaScaler,
      static_cast<float>(_maxDistance),
      _beamCorrectorSum,
      frameSeed,
      outReal.data(),
      outImag.data(),
      &timings);

    if (_debugFlag) {
      std::cerr << "[sonar_sycl] timings_us"
                << " upload=" << timings.upload_us
                << " scatter=" << timings.scatter_us
                << " beam_sum=" << timings.beam_sum_us
                << " correction=" << timings.correction_us
                << " dft=" << timings.dft_us
                << " readback=" << timings.readback_us
                << " total=" << timings.total_us
                << std::endl;
    }
  }

  for (int beam = 0; beam < _nBeams; ++beam) {
    for (int f = 0; f < _nFreq; ++f) {
      const size_t idx = static_cast<size_t>(beam) * static_cast<size_t>(_nFreq) + static_cast<size_t>(f);
      out[static_cast<size_t>(beam)][static_cast<size_t>(f)] = Complex(outReal[idx], outImag[idx]);
    }
  }

  return out;
}

}  // namespace NpsGazeboSonar
