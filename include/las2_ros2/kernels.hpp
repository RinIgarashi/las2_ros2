// CUDA kernels around the LiteAnyStereoV2 TensorRT engine: model input preparation,
// disparity -> depth, and the organized XYZRGB point cloud.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace las2_ros2
{
namespace cuda
{

/// Point layout written by launchDepthToPointCloud (matches PointCloud2 x,y,z,rgb FLOAT32 fields).
struct PointXYZRGB
{
  float x;
  float y;
  float z;
  float rgb;  // packed 0x00RRGGBB reinterpreted as float (PCL / RViz convention)
};

/// Channel layout of an interleaved uint8 image.
struct ImageLayout
{
  int height = 0;
  int width = 0;
  int step = 0;      // bytes per row
  int channels = 3;  // 1 (mono), 3 or 4
  bool bgr = false;  // true: B,G,R(,A) order; false: R,G,B(,A) order (ignored for mono)
};

/// Where the input image sits inside the fixed-size model input. The image is resized by a
/// single factor (never enlarged) to scaled_w x scaled_h and centred; the border around it is
/// filled by repeating the edge pixels (as LiteAnyStereo's InputPadder does).
struct Letterbox
{
  int in_h = 0;
  int in_w = 0;
  int model_h = 0;
  int model_w = 0;
  int scaled_h = 0;
  int scaled_w = 0;
  int top = 0;   // first row of the resized image in the model input
  int left = 0;  // first column of the resized image in the model input
};

/// Letterbox for an in_w x in_h image and a model_w x model_h engine input.
Letterbox makeLetterbox(int in_h, int in_w, int model_h, int model_w);

/// Both stereo images (device, interleaved uint8, same layout) -> planar float RGB model inputs
/// [3, model_h, model_w] with values 0-255 (LiteAnyStereoV2 normalizes inside the network).
/// Mono images are repeated into the three channels. Resizing is bilinear.
void launchModelInputs(
  const uint8_t * left, const uint8_t * right, const ImageLayout & layout, const Letterbox & box,
  float * left_chw, float * right_chw, cudaStream_t stream);

/// Model disparity [model_h, model_w] -> depth [in_h, in_w] in meters (NaN = invalid).
/// Each input pixel takes the nearest model pixel; the disparity is rescaled to input pixels and
/// converted with depth = fx * baseline / disparity. A pixel is invalid if its disparity is not
/// positive, its depth is outside [min_depth, max_depth], or (remove_invisible) its match
/// x - disparity lies left of the right image.
void launchDisparityToDepth(
  const float * model_disp, const Letterbox & box, float fx, float baseline,
  float min_depth, float max_depth, bool remove_invisible, float * depth, cudaStream_t stream);

/// float meters (NaN invalid) -> uint16 millimeters (0 invalid, REP 118).
void launchDepthToU16(const float * depth, uint16_t * out, int count, cudaStream_t stream);

/// Separate color camera used to colorize the cloud: pinhole K with OpenCV distortion
/// (k1, k2, p1, p2, k3, k4, k5, k6; unused terms 0) and pose X_cam = R * X_out + t, where
/// X_out is a point in the cloud output frame.
struct ColorCamera
{
  float fx = 0.f;
  float fy = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  float dist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float max_r2 = 0.f;  // limit of the undistorted radius^2 inside the image (guards wrap-around)
  float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float t[3] = {0, 0, 0};
};

/// Device-side inputs for colorizing the cloud from a ColorCamera.
struct ColorProjection
{
  const uint8_t * image = nullptr;  // device image (layout.step = device row bytes)
  ImageLayout layout;
  ColorCamera camera;
  int * zbuf = nullptr;  // occlusion buffer, one cell per color pixel (layout.height x layout.width)
  int splat_radius = 0;  // each point also covers this many color pixels around its projection
};

/// Organized point cloud: (ceil(h/decimation) x ceil(w/decimation)) points. Points are
/// back-projected in the rectified frame and rotated by rot_out (row-major 3x3) into the
/// output frame. Invalid points are NaN. Color is taken from the color camera when `proj` is
/// given and the point is visible there (inside the image and not occluded); otherwise from
/// the (rectified) left image `color`.
void launchDepthToPointCloud(
  const float * depth, int height, int width,
  const uint8_t * color, const ImageLayout & color_layout,
  float fx, float fy, float cx, float cy, const float rot_out[9], int decimation,
  const ColorProjection * proj, PointXYZRGB * out, cudaStream_t stream);

}  // namespace cuda
}  // namespace las2_ros2
