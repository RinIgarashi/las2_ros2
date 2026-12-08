#include "las2_ros2/stereo_rectifier.hpp"

#include <cmath>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace las2_ros2
{
namespace
{

cv::Matx33d toK(const std::array<double, 9> & k)
{
  return cv::Matx33d(k.data());
}

cv::Mat toD(const sensor_msgs::msg::CameraInfo & ci)
{
  if (ci.d.empty()) {return cv::Mat::zeros(1, 5, CV_64F);}
  cv::Mat d(1, static_cast<int>(ci.d.size()), CV_64F);
  for (size_t i = 0; i < ci.d.size(); ++i) {d.at<double>(0, static_cast<int>(i)) = ci.d[i];}
  return d;
}

bool isFisheye(const sensor_msgs::msg::CameraInfo & ci)
{
  return ci.distortion_model == "equidistant" || ci.distortion_model == "fisheye";
}

bool isIdentityR(const std::array<double, 9> & r)
{
  const double id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double all_zero = 0;
  bool identity = true;
  for (int i = 0; i < 9; ++i) {
    all_zero += std::abs(r[i]);
    identity &= std::abs(r[i] - id[i]) < 1e-9;
  }
  return identity || all_zero == 0;
}

cv::Matx33d toR(const std::array<double, 9> & r)
{
  return isIdentityR(r) ? cv::Matx33d::eye() : cv::Matx33d(r.data());
}

void buildMaps(
  const sensor_msgs::msg::CameraInfo & ci, const cv::Matx33d & R, const cv::Matx34d & P,
  cv::Mat & m1, cv::Mat & m2)
{
  const cv::Size size(static_cast<int>(ci.width), static_cast<int>(ci.height));
  const cv::Matx33d newK(P(0, 0), P(0, 1), P(0, 2), P(1, 0), P(1, 1), P(1, 2), P(2, 0), P(2, 1),
    P(2, 2));
  if (isFisheye(ci)) {
    cv::Mat d = toD(ci).colRange(0, 4).clone();
    cv::fisheye::initUndistortRectifyMap(toK(ci.k), d, R, newK, size, CV_16SC2, m1, m2);
  } else {
    cv::initUndistortRectifyMap(toK(ci.k), toD(ci), R, newK, size, CV_16SC2, m1, m2);
  }
}

}  // namespace

std::optional<StereoRectifier::Mode> StereoRectifier::parseMode(const std::string & s)
{
  if (s == "none") {return Mode::kNone;}
  if (s == "camera_info") {return Mode::kCameraInfo;}
  if (s == "stereo_rectify") {return Mode::kStereoRectify;}
  return std::nullopt;
}

std::string StereoRectifier::signature(
  const sensor_msgs::msg::CameraInfo & l, const sensor_msgs::msg::CameraInfo & r,
  const Extrinsics * e)
{
  std::ostringstream ss;
  ss.precision(9);
  for (const auto * ci : {&l, &r}) {
    ss << ci->width << 'x' << ci->height << ci->distortion_model << '|';
    for (double v : ci->k) {ss << v << ',';}
    for (double v : ci->d) {ss << v << ',';}
    for (double v : ci->r) {ss << v << ',';}
    for (double v : ci->p) {ss << v << ',';}
  }
  if (e) {
    for (int i = 0; i < 9; ++i) {ss << e->R.val[i] << ',';}
    for (int i = 0; i < 3; ++i) {ss << e->t[i] << ',';}
  }
  return ss.str();
}

bool StereoRectifier::configure(
  const sensor_msgs::msg::CameraInfo & left, const sensor_msgs::msg::CameraInfo & right,
  const Extrinsics * ext, std::string & error)
{
  const std::string sig = signature(left, right, mode_ == Mode::kStereoRectify ? ext : nullptr);
  if (ready_ && sig == sig_) {return true;}
  ready_ = false;
  warning_.clear();

  if (left.width == 0 || left.height == 0) {
    error = "left CameraInfo has zero width/height";
    return false;
  }
  if (mode_ != Mode::kNone && (left.width != right.width || left.height != right.height)) {
    error = "left/right CameraInfo resolutions differ";
    return false;
  }

  Model m;
  m.width = static_cast<int>(left.width);
  m.height = static_cast<int>(left.height);
  cv::Matx34d P1, P2;
  cv::Matx33d R1 = cv::Matx33d::eye();

  if (mode_ == Mode::kStereoRectify) {
    if (!ext) {
      error = "stereo_rectify needs left->right extrinsics (TF between camera frames)";
      return false;
    }
    const cv::Size size(m.width, m.height);
    cv::Mat R1m, R2m, P1m, P2m, Q;
    if (isFisheye(left) || isFisheye(right)) {
      cv::fisheye::stereoRectify(
        toK(left.k), toD(left).colRange(0, 4), toK(right.k), toD(right).colRange(0, 4), size,
        ext->R, ext->t, R1m, R2m, P1m, P2m, Q, cv::CALIB_ZERO_DISPARITY, size, 0.0, 1.0);
    } else {
      cv::stereoRectify(
        toK(left.k), toD(left), toK(right.k), toD(right), size, ext->R, ext->t,
        R1m, R2m, P1m, P2m, Q, cv::CALIB_ZERO_DISPARITY, 0.0, size);
    }
    R1 = cv::Matx33d(R1m);
    P1 = cv::Matx34d(P1m);
    P2 = cv::Matx34d(P2m);
    buildMaps(left, R1, P1, map_l1_, map_l2_);
    buildMaps(right, cv::Matx33d(R2m), P2, map_r1_, map_r2_);
  } else {
    P1 = cv::Matx34d(left.p.data());
    P2 = cv::Matx34d(right.p.data());
    if (P1(0, 0) <= 0) {
      // No projection matrix published: fall back to K (assumes already rectified).
      const auto & k = left.k;
      P1 = cv::Matx34d(k[0], k[1], k[2], 0, k[3], k[4], k[5], 0, k[6], k[7], k[8], 0);
    }
    if (mode_ == Mode::kCameraInfo) {
      if (P2(0, 0) <= 0) {
        error = "right CameraInfo has no projection matrix P";
        return false;
      }
      R1 = toR(left.r);
      buildMaps(left, R1, P1, map_l1_, map_l2_);
      buildMaps(right, toR(right.r), P2, map_r1_, map_r2_);
      if (isIdentityR(left.r) && isIdentityR(right.r) && std::abs(right.p[3]) < 1e-12) {
        warning_ =
          "CameraInfo R is identity on both cameras and right P has no Tx: images will only be "
          "undistorted, not stereo-rectified. Consider rectify.mode: stereo_rectify.";
      }
    }
  }

  m.fx = P1(0, 0);
  m.fy = P1(1, 1);
  m.cx = P1(0, 2);
  m.cy = P1(1, 2);
  for (int i = 0; i < 12; ++i) {m.P[i] = P1.val[i];}
  m.P[3] = 0.0;
  if (P2(0, 0) > 0 && std::abs(P2(0, 3)) > 1e-12) {
    m.baseline = std::abs(P2(0, 3)) / P2(0, 0);  // P2[3] = -fx * B (sign varies by driver)
  }
  // Points are computed in the rectified frame; R1 maps optical -> rectified, so R1^T back.
  const cv::Matx33d Rt = R1.t();
  for (int i = 0; i < 9; ++i) {m.rect_to_optical[i] = Rt.val[i];}

  model_ = m;
  sig_ = sig;
  ready_ = true;
  return true;
}

void StereoRectifier::rectifyLeft(const cv::Mat & in, cv::Mat & out) const
{
  cv::remap(in, out, map_l1_, map_l2_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
}

void StereoRectifier::rectifyRight(const cv::Mat & in, cv::Mat & out) const
{
  cv::remap(in, out, map_r1_, map_r2_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
}

}  // namespace las2_ros2
