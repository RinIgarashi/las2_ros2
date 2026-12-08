#include "las2_ros2/kernels.hpp"

#include <math_constants.h>

#include <algorithm>
#include <cmath>

namespace las2_ros2
{
namespace cuda
{
namespace
{

const dim3 kBlock(32, 8);

dim3 gridFor(int width, int height, int depth = 1)
{
  return dim3(
    (width + kBlock.x - 1) / kBlock.x, (height + kBlock.y - 1) / kBlock.y,
    static_cast<unsigned>(depth));
}

/// Byte offset of RGB channel c (0=R, 1=G, 2=B) inside one pixel.
__device__ __forceinline__ int channelOffset(int c, int channels, bool bgr)
{
  if (channels == 1) {return 0;}
  return bgr ? 2 - c : c;
}

// -----------------------------------------------------------------------------
// Model inputs
// -----------------------------------------------------------------------------

/// One thread per model input pixel; blockIdx.z selects the left (0) or right (1) image.
__global__ void modelInputKernel(
  const uint8_t * __restrict__ left, const uint8_t * __restrict__ right, ImageLayout l,
  Letterbox b, float * __restrict__ left_chw, float * __restrict__ right_chw)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= b.model_w || y >= b.model_h) {return;}
  const uint8_t * src = blockIdx.z == 0 ? left : right;
  float * dst = blockIdx.z == 0 ? left_chw : right_chw;

  // Pixel of the resized image; the padding repeats its edge.
  const int xs = min(max(x - b.left, 0), b.scaled_w - 1);
  const int ys = min(max(y - b.top, 0), b.scaled_h - 1);

  // Bilinear sample of the input at the centre of that pixel (exact when not resized).
  const float u = fminf(fmaxf((xs + 0.5f) * b.in_w / b.scaled_w - 0.5f, 0.f), b.in_w - 1.f);
  const float v = fminf(fmaxf((ys + 0.5f) * b.in_h / b.scaled_h - 0.5f, 0.f), b.in_h - 1.f);
  const int u0 = static_cast<int>(u);
  const int v0 = static_cast<int>(v);
  const int u1 = min(u0 + 1, b.in_w - 1);
  const int v1 = min(v0 + 1, b.in_h - 1);
  const float au = u - u0;
  const float av = v - v0;
  const uint8_t * row0 = src + static_cast<size_t>(v0) * l.step;
  const uint8_t * row1 = src + static_cast<size_t>(v1) * l.step;

  const size_t plane = static_cast<size_t>(b.model_h) * b.model_w;
  const size_t i = static_cast<size_t>(y) * b.model_w + x;
  for (int c = 0; c < 3; ++c) {
    const int o = channelOffset(c, l.channels, l.bgr);
    const float top = row0[u0 * l.channels + o] + au *
      (row0[u1 * l.channels + o] - row0[u0 * l.channels + o]);
    const float bottom = row1[u0 * l.channels + o] + au *
      (row1[u1 * l.channels + o] - row1[u0 * l.channels + o]);
    dst[c * plane + i] = top + av * (bottom - top);
  }
}

// -----------------------------------------------------------------------------
// Disparity -> depth
// -----------------------------------------------------------------------------

__global__ void disparityToDepthKernel(
  const float * __restrict__ model_disp, Letterbox b, float focal_baseline, float disp_scale,
  float min_depth, float max_depth, bool remove_invisible, float * __restrict__ depth)
{
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= b.in_w || y >= b.in_h) {return;}

  // Nearest model pixel: interpolating across object boundaries would create flying points.
  const int mx = b.left + min(
    max(__float2int_rn((x + 0.5f) * b.scaled_w / b.in_w - 0.5f), 0), b.scaled_w - 1);
  const int my = b.top + min(
    max(__float2int_rn((y + 0.5f) * b.scaled_h / b.in_h - 0.5f), 0), b.scaled_h - 1);
  const float d = model_disp[my * b.model_w + mx] * disp_scale;

  float z = CUDART_NAN_F;
  if (d > 0.f && isfinite(d) && (!remove_invisible || x - d >= 0.f)) {
    const float zz = focal_baseline / d;
    if (zz >= min_depth && zz <= max_depth) {z = zz;}
  }
  depth[y * b.in_w + x] = z;
}

__global__ void depthToU16Kernel(const float * __restrict__ depth, uint16_t * __restrict__ out, int n)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {return;}
  const float mm = rintf(depth[i] * 1000.f);
  out[i] = (isfinite(mm) && mm > 0.f && mm <= 65535.f) ? static_cast<uint16_t>(mm) : 0;
}

// -----------------------------------------------------------------------------
// Point cloud
// -----------------------------------------------------------------------------

// Occlusion test tolerance: a point keeps the color camera's color when its depth (in the
// color camera) is within kOccRel * z + kOccAbs of the nearest point seen in that z-buffer cell.
constexpr float kOccRel = 0.02f;
constexpr float kOccAbs = 0.01f;  // [m]

struct Rot3
{
  float m[9];
};

struct CloudGeometry
{
  const float * depth;
  int height;
  int width;
  float fx;
  float fy;
  float cx;
  float cy;
  Rot3 rot;
  int dec;
  int out_w;
  int out_h;
};

/// Back-project output grid cell (u, v) into the output frame. Returns false for invalid depth.
__device__ __forceinline__ bool cloudPoint(const CloudGeometry & g, int u, int v, float3 & p)
{
  const int x = u * g.dec;
  const int y = v * g.dec;
  const float z = g.depth[y * g.width + x];
  if (!isfinite(z)) {return false;}
  const float xr = (x - g.cx) * z / g.fx;
  const float yr = (y - g.cy) * z / g.fy;
  p.x = g.rot.m[0] * xr + g.rot.m[1] * yr + g.rot.m[2] * z;
  p.y = g.rot.m[3] * xr + g.rot.m[4] * yr + g.rot.m[5] * z;
  p.z = g.rot.m[6] * xr + g.rot.m[7] * yr + g.rot.m[8] * z;
  return true;
}

/// Project an output-frame point into the color image (OpenCV pinhole + distortion model).
/// Returns false when the point is behind the camera or outside the image.
__device__ __forceinline__ bool projectToColor(
  const ColorProjection & cp, const float3 & p, int & px, int & py, float & zc)
{
  const ColorCamera & c = cp.camera;
  const float X = c.R[0] * p.x + c.R[1] * p.y + c.R[2] * p.z + c.t[0];
  const float Y = c.R[3] * p.x + c.R[4] * p.y + c.R[5] * p.z + c.t[1];
  const float Z = c.R[6] * p.x + c.R[7] * p.y + c.R[8] * p.z + c.t[2];
  if (!(Z > 1e-6f)) {return false;}
  const float x = X / Z;
  const float y = Y / Z;
  const float r2 = x * x + y * y;
  if (r2 > c.max_r2) {return false;}
  const float * d = c.dist;
  const float radial = (1.f + r2 * (d[0] + r2 * (d[1] + r2 * d[4]))) /
    (1.f + r2 * (d[5] + r2 * (d[6] + r2 * d[7])));
  const float xd = x * radial + 2.f * d[2] * x * y + d[3] * (r2 + 2.f * x * x);
  const float yd = y * radial + d[2] * (r2 + 2.f * y * y) + 2.f * d[3] * x * y;
  px = __float2int_rn(c.fx * xd + c.cx);
  py = __float2int_rn(c.fy * yd + c.cy);
  zc = Z;
  return px >= 0 && py >= 0 && px < cp.layout.width && py < cp.layout.height;
}

/// Pass 1: nearest depth per color pixel (positive floats compare as ints). Each point covers
/// a (2r+1)^2 footprint so that sparse points of a surface still hide what is behind it.
__global__ void colorZBufferKernel(CloudGeometry g, ColorProjection cp)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= g.out_w || v >= g.out_h) {return;}
  float3 p;
  int px, py;
  float zc;
  if (!cloudPoint(g, u, v, p) || !projectToColor(cp, p, px, py, zc)) {return;}
  const int r = cp.splat_radius;
  const int zi = __float_as_int(zc);
  for (int y = max(0, py - r); y <= min(cp.layout.height - 1, py + r); ++y) {
    for (int x = max(0, px - r); x <= min(cp.layout.width - 1, px + r); ++x) {
      atomicMin(cp.zbuf + y * cp.layout.width + x, zi);
    }
  }
}

__device__ __forceinline__ uint32_t packRgb(
  const uint8_t * img, int step, int channels, bool bgr, int x, int y)
{
  const uint8_t * px = img + static_cast<size_t>(y) * step + x * channels;
  const uint32_t r = px[channelOffset(0, channels, bgr)];
  const uint32_t g = px[channelOffset(1, channels, bgr)];
  const uint32_t b = px[channelOffset(2, channels, bgr)];
  return (r << 16) | (g << 8) | b;
}

/// Pass 2: write points; color from the color camera if visible there, else from the left image.
__global__ void depthToPointCloudKernel(
  CloudGeometry g, const uint8_t * __restrict__ color, int c_step, int c_channels, bool c_bgr,
  bool use_proj, ColorProjection cp, PointXYZRGB * __restrict__ out)
{
  const int u = blockIdx.x * blockDim.x + threadIdx.x;
  const int v = blockIdx.y * blockDim.y + threadIdx.y;
  if (u >= g.out_w || v >= g.out_h) {return;}

  PointXYZRGB o;
  float3 p;
  const bool valid = cloudPoint(g, u, v, p);
  if (valid) {
    o.x = p.x;
    o.y = p.y;
    o.z = p.z;
  } else {
    o.x = o.y = o.z = CUDART_NAN_F;
  }

  uint32_t rgb = 0;
  bool done = false;
  if (use_proj && valid) {
    int px, py;
    float zc;
    if (projectToColor(cp, p, px, py, zc)) {
      const float znear = __int_as_float(cp.zbuf[py * cp.layout.width + px]);
      if (zc <= znear + kOccRel * znear + kOccAbs) {
        rgb = packRgb(cp.image, cp.layout.step, cp.layout.channels, cp.layout.bgr, px, py);
        done = true;
      }
    }
  }
  if (!done && color) {
    rgb = packRgb(color, c_step, c_channels, c_bgr, u * g.dec, v * g.dec);
  }
  o.rgb = __uint_as_float(rgb);
  out[v * g.out_w + u] = o;
}

}  // namespace

Letterbox makeLetterbox(int in_h, int in_w, int model_h, int model_w)
{
  Letterbox b;
  b.in_h = in_h;
  b.in_w = in_w;
  b.model_h = model_h;
  b.model_w = model_w;
  const double s = std::min(
    {1.0, static_cast<double>(model_w) / in_w, static_cast<double>(model_h) / in_h});
  b.scaled_w = std::clamp(static_cast<int>(std::lround(in_w * s)), 1, model_w);
  b.scaled_h = std::clamp(static_cast<int>(std::lround(in_h * s)), 1, model_h);
  b.left = (model_w - b.scaled_w) / 2;
  b.top = (model_h - b.scaled_h) / 2;
  return b;
}

void launchModelInputs(
  const uint8_t * left, const uint8_t * right, const ImageLayout & layout, const Letterbox & box,
  float * left_chw, float * right_chw, cudaStream_t stream)
{
  modelInputKernel<<<gridFor(box.model_w, box.model_h, 2), kBlock, 0, stream>>>(
    left, right, layout, box, left_chw, right_chw);
}

void launchDisparityToDepth(
  const float * model_disp, const Letterbox & box, float fx, float baseline,
  float min_depth, float max_depth, bool remove_invisible, float * depth, cudaStream_t stream)
{
  const float disp_scale = static_cast<float>(box.in_w) / box.scaled_w;
  disparityToDepthKernel<<<gridFor(box.in_w, box.in_h), kBlock, 0, stream>>>(
    model_disp, box, fx * baseline, disp_scale, min_depth, max_depth, remove_invisible, depth);
}

void launchDepthToU16(const float * depth, uint16_t * out, int count, cudaStream_t stream)
{
  const int threads = 256;
  depthToU16Kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(depth, out, count);
}

void launchDepthToPointCloud(
  const float * depth, int height, int width,
  const uint8_t * color, const ImageLayout & cl,
  float fx, float fy, float cx, float cy, const float rot_out[9], int decimation,
  const ColorProjection * proj, PointXYZRGB * out, cudaStream_t stream)
{
  CloudGeometry g;
  g.depth = depth;
  g.height = height;
  g.width = width;
  g.fx = fx;
  g.fy = fy;
  g.cx = cx;
  g.cy = cy;
  for (int i = 0; i < 9; ++i) {g.rot.m[i] = rot_out[i];}
  g.dec = decimation < 1 ? 1 : decimation;
  g.out_w = (width + g.dec - 1) / g.dec;
  g.out_h = (height + g.dec - 1) / g.dec;

  const dim3 grd = gridFor(g.out_w, g.out_h);
  ColorProjection cp;
  if (proj) {
    cp = *proj;
    // 0x7f7f7f7f is a large positive float: "nothing seen yet".
    cudaMemsetAsync(
      cp.zbuf, 0x7f, static_cast<size_t>(cp.layout.width) * cp.layout.height * sizeof(int),
      stream);
    colorZBufferKernel<<<grd, kBlock, 0, stream>>>(g, cp);
  }
  depthToPointCloudKernel<<<grd, kBlock, 0, stream>>>(
    g, color, cl.step, cl.channels, cl.bgr, proj != nullptr, cp, out);
}

}  // namespace cuda
}  // namespace las2_ros2
