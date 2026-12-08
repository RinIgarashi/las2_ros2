#include "las2_ros2/trt_stereo_engine.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

namespace las2_ros2
{
namespace
{

// Tensor names of models/export_onnx.sh (LiteAnyStereo export_onnx.py).
constexpr const char * kLeft = "left";
constexpr const char * kRight = "right";
constexpr const char * kDisparity = "disparity";

/// Forwards TensorRT warnings and errors to the node logger.
class Logger : public nvinfer1::ILogger
{
public:
  explicit Logger(TrtStereoEngine::LogFn fn)
  : fn_(std::move(fn)) {}

  void log(Severity severity, const char * msg) noexcept override
  {
    if (severity > Severity::kWARNING) {return;}
    const std::string text = std::string("[TensorRT] ") + msg;
    if (fn_) {
      fn_(severity == Severity::kWARNING ? 1 : 0, text);
    } else {
      std::cerr << text << std::endl;
    }
  }

private:
  TrtStereoEngine::LogFn fn_;
};

std::string shapeString(const nvinfer1::Dims & d)
{
  std::string s = "[";
  for (int i = 0; i < d.nbDims; ++i) {
    s += (i ? "," : "") + std::to_string(d.d[i]);
  }
  return s + "]";
}

}  // namespace

void TrtStereoEngine::check(cudaError_t err, const char * what) const
{
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("[las2_ros2] ") + what + ": " + cudaGetErrorString(err));
  }
}

TrtStereoEngine::TrtStereoEngine(const std::string & engine_path, LogFn log)
: log_(std::move(log))
{
  std::ifstream file(engine_path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("[las2_ros2] Cannot open engine file: " + engine_path);
  }
  const std::vector<char> blob(
    (std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

  trt_logger_ = std::make_unique<Logger>(log_);
  runtime_.reset(nvinfer1::createInferRuntime(*trt_logger_));
  if (!runtime_) {throw std::runtime_error("[las2_ros2] createInferRuntime failed");}
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) {
    throw std::runtime_error(
            "[las2_ros2] Cannot load " + engine_path + ". Engines only run with the TensorRT "
            "version and GPU they were built with: rebuild it with models/build_engine.sh");
  }

  // Expect exactly the I/O of models/export_onnx.sh: two float32 [1,3,H,W] images -> one
  // float32 disparity with H*W elements.
  auto has_input = [this](const char * name) {
      for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char * n = engine_->getIOTensorName(i);
        if (std::string(n) == name) {
          return engine_->getTensorIOMode(n) == nvinfer1::TensorIOMode::kINPUT;
        }
      }
      return false;
    };
  const bool io_ok = engine_->getNbIOTensors() == 3 && has_input(kLeft) && has_input(kRight) &&
    engine_->getTensorIOMode(kDisparity) == nvinfer1::TensorIOMode::kOUTPUT;
  if (!io_ok) {
    throw std::runtime_error(
            "[las2_ros2] " + engine_path + " is not a LiteAnyStereoV2 engine (expected inputs "
            "'left', 'right' and output 'disparity'; create it with models/export_onnx.sh)");
  }
  for (const char * name : {kLeft, kRight, kDisparity}) {
    if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("[las2_ros2] Tensor '") + name + "' must be float32");
    }
  }
  const nvinfer1::Dims in = engine_->getTensorShape(kLeft);
  const nvinfer1::Dims in_r = engine_->getTensorShape(kRight);
  const nvinfer1::Dims out = engine_->getTensorShape(kDisparity);
  if (in.nbDims != 4 || in.d[0] != 1 || in.d[1] != 3 || in.d[2] <= 0 || in.d[3] <= 0 ||
    shapeString(in) != shapeString(in_r))
  {
    throw std::runtime_error(
            "[las2_ros2] Inputs must both have the fixed shape [1,3,H,W], got left " +
            shapeString(in) + ", right " + shapeString(in_r));
  }
  model_h_ = static_cast<int>(in.d[2]);
  model_w_ = static_cast<int>(in.d[3]);
  int64_t out_count = 1;
  for (int i = 0; i < out.nbDims; ++i) {out_count *= out.d[i];}
  if (out_count != static_cast<int64_t>(model_h_) * model_w_) {
    throw std::runtime_error(
            "[las2_ros2] Disparity " + shapeString(out) + " does not match the input size " +
            std::to_string(model_h_) + "x" + std::to_string(model_w_));
  }

  context_.reset(engine_->createExecutionContext());
  if (!context_) {throw std::runtime_error("[las2_ros2] createExecutionContext failed");}
  check(cudaStreamCreate(&stream_), "cudaStreamCreate");
  check(cudaEventCreate(&start_), "cudaEventCreate");
  check(cudaEventCreate(&stop_), "cudaEventCreate");

  const size_t pixels = static_cast<size_t>(model_h_) * model_w_;
  model_left_.reserve(3 * pixels);
  model_right_.reserve(3 * pixels);
  model_disp_.reserve(pixels);
  context_->setTensorAddress(kLeft, model_left_.get());
  context_->setTensorAddress(kRight, model_right_.get());
  context_->setTensorAddress(kDisparity, model_disp_.get());

  if (log_) {
    log_(
      2, "Loaded LiteAnyStereoV2 engine " + engine_path + " (input " + std::to_string(model_w_) +
      "x" + std::to_string(model_h_) + ")");
  }
}

TrtStereoEngine::~TrtStereoEngine()
{
  if (stream_) {cudaStreamSynchronize(stream_);}
  context_.reset();
  engine_.reset();
  runtime_.reset();
  if (start_) {cudaEventDestroy(start_);}
  if (stop_) {cudaEventDestroy(stop_);}
  if (stream_) {cudaStreamDestroy(stream_);}
}

void TrtStereoEngine::process(
  const HostImage & left, const HostImage & right, const StereoParams & p,
  const StereoOutputs & out, const ColorProvider & color_provider)
{
  const cuda::ImageLayout & ll = left.layout;
  const cuda::ImageLayout & rl = right.layout;
  if (!left.data || !right.data) {throw std::invalid_argument("[las2_ros2] null image");}
  if (ll.height != rl.height || ll.width != rl.width || ll.channels != rl.channels ||
    ll.bgr != rl.bgr)
  {
    throw std::invalid_argument("[las2_ros2] left/right images differ in size or encoding");
  }
  const int H = ll.height;
  const int W = ll.width;
  const size_t pixels = static_cast<size_t>(H) * W;

  // Upload both images with tightly packed rows.
  cuda::ImageLayout dev = ll;
  dev.step = W * ll.channels;
  left_u8_.reserve(static_cast<size_t>(dev.step) * H);
  right_u8_.reserve(static_cast<size_t>(dev.step) * H);
  check(cudaEventRecord(start_, stream_), "cudaEventRecord");
  check(
    cudaMemcpy2DAsync(
      left_u8_.get(), dev.step, left.data, ll.step, dev.step, H, cudaMemcpyHostToDevice, stream_),
    "upload left image");
  check(
    cudaMemcpy2DAsync(
      right_u8_.get(), dev.step, right.data, rl.step, dev.step, H, cudaMemcpyHostToDevice, stream_),
    "upload right image");

  // Inference.
  const cuda::Letterbox box = cuda::makeLetterbox(H, W, model_h_, model_w_);
  cuda::launchModelInputs(
    left_u8_.get(), right_u8_.get(), dev, box, model_left_.get(), model_right_.get(), stream_);
  if (!context_->enqueueV3(stream_)) {
    throw std::runtime_error("[las2_ros2] TensorRT inference (enqueueV3) failed");
  }

  // Depth.
  depth_.reserve(pixels);
  cuda::launchDisparityToDepth(
    model_disp_.get(), box, p.fx, p.baseline, p.min_depth, p.max_depth, p.remove_invisible,
    depth_.get(), stream_);
  if (out.depth_f32) {
    check(
      cudaMemcpyAsync(
        out.depth_f32, depth_.get(), pixels * sizeof(float), cudaMemcpyDeviceToHost, stream_),
      "download depth");
  }
  if (out.depth_u16) {
    depth_u16_.reserve(pixels);
    cuda::launchDepthToU16(depth_.get(), depth_u16_.get(), static_cast<int>(pixels), stream_);
    check(
      cudaMemcpyAsync(
        out.depth_u16, depth_u16_.get(), pixels * sizeof(uint16_t), cudaMemcpyDeviceToHost,
        stream_),
      "download depth");
  }

  // Point cloud.
  if (out.cloud) {
    const int dec = std::max(1, p.cloud_decimation);
    const size_t points = static_cast<size_t>((H + dec - 1) / dec) * ((W + dec - 1) / dec);
    cloud_.reserve(points);
    const ColorInput * color = nullptr;
    if (color_provider) {
      // Pick the color image only after inference: a color frame that arrives later than the
      // stereo pair (larger image, separate sensor) is then already available.
      check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
      color = color_provider();
    }
    cuda::ColorProjection proj;
    const bool use_color = color && color->image.data;
    if (use_color) {
      const cuda::ImageLayout & cl = color->image.layout;
      const int crow = cl.width * cl.channels;
      color_u8_.reserve(static_cast<size_t>(crow) * cl.height);
      check(
        cudaMemcpy2DAsync(
          color_u8_.get(), crow, color->image.data, cl.step, crow, cl.height,
          cudaMemcpyHostToDevice, stream_),
        "upload color image");
      proj.image = color_u8_.get();
      proj.layout = cl;
      proj.layout.step = crow;
      proj.camera = color->camera;
      // Spacing of neighbouring cloud points in the color image: each point covers half of it
      // around its projection so that a surface leaves no holes for the background to show.
      const float px_per_point = color->camera.fx * dec / std::max(p.fx, 1e-3f);
      proj.splat_radius = static_cast<int>(px_per_point / 2.f);
      zbuf_.reserve(static_cast<size_t>(cl.width) * cl.height);
      proj.zbuf = zbuf_.get();
    }
    cuda::launchDepthToPointCloud(
      depth_.get(), H, W, left_u8_.get(), dev, p.fx, p.fy, p.cx, p.cy, p.cloud_rotation, dec,
      use_color ? &proj : nullptr, cloud_.get(), stream_);
    check(
      cudaMemcpyAsync(
        out.cloud, cloud_.get(), points * sizeof(cuda::PointXYZRGB), cudaMemcpyDeviceToHost,
        stream_),
      "download point cloud");
  }

  check(cudaEventRecord(stop_, stream_), "cudaEventRecord");
  check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  check(cudaGetLastError(), "CUDA kernel");
  cudaEventElapsedTime(&last_gpu_ms_, start_, stop_);
}

void TrtStereoEngine::warmup(int iterations)
{
  const std::vector<uint8_t> gray(static_cast<size_t>(model_h_) * model_w_, 128);
  HostImage img;
  img.data = gray.data();
  img.layout.height = model_h_;
  img.layout.width = model_w_;
  img.layout.step = model_w_;
  img.layout.channels = 1;
  StereoParams p;
  p.fx = p.fy = 500.f;
  p.cx = model_w_ / 2.f;
  p.cy = model_h_ / 2.f;
  p.baseline = 0.05f;
  for (int i = 0; i < iterations; ++i) {
    process(img, img, p, StereoOutputs{});
  }
}

}  // namespace las2_ros2
