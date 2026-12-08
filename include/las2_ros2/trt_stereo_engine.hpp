// Runs a LiteAnyStereoV2 TensorRT engine (models/export_onnx.sh + models/build_engine.sh) and
// turns its disparity into depth and an organized point cloud on the GPU.
#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "las2_ros2/kernels.hpp"

namespace las2_ros2
{

/// Host-side interleaved uint8 image (mono8 / rgb8 / bgr8 / rgba8 / bgra8).
struct HostImage
{
  const uint8_t * data = nullptr;
  cuda::ImageLayout layout;
};

struct StereoParams
{
  float fx = 0.f;   // rectified focal length [px] at input resolution
  float fy = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  float baseline = 0.f;  // [m]
  float min_depth = 0.f;
  float max_depth = 1e9f;
  bool remove_invisible = true;
  // Rotation applied to points (row-major), e.g. rectified -> optical frame.
  float cloud_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  int cloud_decimation = 1;
};

/// Optional color camera used to colorize the point cloud (see cuda::ColorCamera).
struct ColorInput
{
  HostImage image;
  cuda::ColorCamera camera;
};

/// Host output buffers (nullptr = not requested). Sizes are the caller's responsibility:
///   depth_f32: H*W floats, depth_u16: H*W uint16, cloud: ceil(H/d)*ceil(W/d) points.
struct StereoOutputs
{
  float * depth_f32 = nullptr;
  uint16_t * depth_u16 = nullptr;
  cuda::PointXYZRGB * cloud = nullptr;
};

/// Growable device allocation (contents are not preserved when it grows).
template<typename T>
class DeviceBuffer
{
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() {release();}
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer & operator=(const DeviceBuffer &) = delete;

  /// Make room for at least `count` elements.
  void reserve(size_t count);
  T * get() const {return ptr_;}

private:
  void release()
  {
    if (ptr_) {cudaFree(ptr_);}
    ptr_ = nullptr;
    capacity_ = 0;
  }
  T * ptr_ = nullptr;
  size_t capacity_ = 0;
};

template<typename T>
void DeviceBuffer<T>::reserve(size_t count)
{
  if (count <= capacity_) {return;}
  release();
  const cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&ptr_), count * sizeof(T));
  if (err != cudaSuccess) {
    ptr_ = nullptr;
    throw std::runtime_error(
            "[las2_ros2] cudaMalloc(" + std::to_string(count * sizeof(T)) + " bytes) failed: " +
            cudaGetErrorString(err));
  }
  capacity_ = count;
}

class TrtStereoEngine
{
public:
  using LogFn = std::function<void (int severity, const std::string & msg)>;  // 0=err,1=warn,2=info
  /// Called once the depth is ready (after inference), so that a color image that arrives
  /// later than the stereo pair can still be used. Returns nullptr to use the left image colors.
  using ColorProvider = std::function<const ColorInput * ()>;

  explicit TrtStereoEngine(const std::string & engine_path, LogFn log = nullptr);
  ~TrtStereoEngine();
  TrtStereoEngine(const TrtStereoEngine &) = delete;
  TrtStereoEngine & operator=(const TrtStereoEngine &) = delete;

  /// Upload -> model inputs -> inference -> depth (+ cloud) -> download. `color` (optional)
  /// supplies a separate camera to colorize the cloud; without it the cloud takes its color
  /// from the left image. Blocks until the results are in `outputs`.
  void process(
    const HostImage & left, const HostImage & right, const StereoParams & params,
    const StereoOutputs & outputs, const ColorProvider & color = nullptr);

  /// Run `iterations` inferences on a gray image (first runs are slower).
  void warmup(int iterations);

  int modelHeight() const {return model_h_;}
  int modelWidth() const {return model_w_;}
  /// GPU time of the last process() call [ms] (upload .. download).
  float lastGpuMs() const {return last_gpu_ms_;}

private:
  void check(cudaError_t err, const char * what) const;

  LogFn log_;
  std::unique_ptr<nvinfer1::ILogger> trt_logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
  int model_h_ = 0;
  int model_w_ = 0;
  float last_gpu_ms_ = 0.f;

  // Engine I/O (fixed size).
  DeviceBuffer<float> model_left_;
  DeviceBuffer<float> model_right_;
  DeviceBuffer<float> model_disp_;
  // Per-frame data (grows with the input size).
  DeviceBuffer<uint8_t> left_u8_;
  DeviceBuffer<uint8_t> right_u8_;
  DeviceBuffer<float> depth_;
  DeviceBuffer<uint16_t> depth_u16_;
  DeviceBuffer<cuda::PointXYZRGB> cloud_;
  DeviceBuffer<uint8_t> color_u8_;
  DeviceBuffer<int> zbuf_;
};

}  // namespace las2_ros2
