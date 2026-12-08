// Generic stereo rectification driven only by CameraInfo (and optionally TF extrinsics).
#pragma once

#include <array>
#include <optional>
#include <string>

#include <opencv2/core.hpp>
#include <sensor_msgs/msg/camera_info.hpp>

namespace las2_ros2
{

class StereoRectifier
{
public:
  enum class Mode
  {
    kNone,          // images are already rectified (e.g. RealSense image_rect_raw)
    kCameraInfo,    // undistort + rectify with K, D, R, P from each CameraInfo
    kStereoRectify  // compute R/P with cv::stereoRectify from K, D and left->right extrinsics
  };

  /// Left->right extrinsics: X_right = R * X_left + t (i.e. TF transform right <- left).
  struct Extrinsics
  {
    cv::Matx33d R;
    cv::Vec3d t;
  };

  /// Rectified (output) camera model of the left image.
  struct Model
  {
    int width = 0;
    int height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    /// Baseline derived from the rectification itself (> 0 only in kStereoRectify mode, or in
    /// kCameraInfo / kNone mode when the right P carries Tx). 0 = unknown.
    double baseline = 0;
    /// Rotation rectified -> left optical frame (row-major), for point cloud output.
    std::array<double, 9> rect_to_optical{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::array<double, 12> P{};  // 3x4 rectified projection of the left camera
  };

  static std::optional<Mode> parseMode(const std::string & s);

  explicit StereoRectifier(Mode mode)
  : mode_(mode) {}

  Mode mode() const {return mode_;}
  bool needsExtrinsics() const {return mode_ == Mode::kStereoRectify;}

  /// (Re)build maps when the CameraInfos changed. Returns false and fills `error` on failure.
  bool configure(
    const sensor_msgs::msg::CameraInfo & left, const sensor_msgs::msg::CameraInfo & right,
    const Extrinsics * extrinsics, std::string & error);

  bool ready() const {return ready_;}
  const Model & model() const {return model_;}
  /// Non-fatal configuration hints (e.g. "R is identity on both sides").
  const std::string & warning() const {return warning_;}

  /// Remap a (distorted / unrectified) image. Only valid when mode != kNone.
  void rectifyLeft(const cv::Mat & in, cv::Mat & out) const;
  void rectifyRight(const cv::Mat & in, cv::Mat & out) const;

private:
  static std::string signature(
    const sensor_msgs::msg::CameraInfo & l, const sensor_msgs::msg::CameraInfo & r,
    const Extrinsics * e);

  Mode mode_;
  bool ready_ = false;
  std::string sig_;
  std::string warning_;
  Model model_;
  cv::Mat map_l1_, map_l2_, map_r1_, map_r2_;
};

}  // namespace las2_ros2
