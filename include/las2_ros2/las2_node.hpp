// LiteAnyStereoV2 (LAS2) ROS 2 node (sensor agnostic).
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include "las2_ros2/stereo_rectifier.hpp"
#include "las2_ros2/trt_stereo_engine.hpp"

namespace las2_ros2
{

class Las2StereoNode : public rclcpp::Node
{
public:
  explicit Las2StereoNode(const rclcpp::NodeOptions & options);
  ~Las2StereoNode() override;

private:
  using Image = sensor_msgs::msg::Image;
  using CameraInfo = sensor_msgs::msg::CameraInfo;
  using SyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

  struct Frame
  {
    Image::ConstSharedPtr left;
    Image::ConstSharedPtr right;
  };

  enum class BaselineSource { kAuto, kCameraInfo, kTf, kParam };
  enum class ColorSource { kLeftImage, kCamera };

  void declareParameters();
  void onStereo(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right);
  void workerLoop();
  void processFrame(const Frame & frame);
  std::optional<StereoRectifier::Extrinsics> lookupExtrinsics(
    const std::string & left_frame, const std::string & right_frame);
  std::optional<double> resolveBaseline(
    const CameraInfo & left, const CameraInfo & right, const StereoRectifier::Model & model);
  /// Color camera input for the frame stamped `stamp` (pointcloud.color.source = camera).
  /// Returns false (cloud keeps the left image colors) when no usable color frame is available.
  bool prepareColor(
    const builtin_interfaces::msg::Time & stamp, const std::string & left_frame,
    ColorInput & color, Image::ConstSharedPtr & color_msg);

  // parameters
  std::string engine_path_;
  std::string depth_encoding_;
  std::string frame_id_override_;
  double min_depth_ = 0.0;
  double max_depth_ = 0.0;
  bool remove_invisible_ = true;
  bool publish_cloud_ = true;
  int cloud_decimation_ = 1;
  ColorSource color_source_ = ColorSource::kLeftImage;
  double color_max_time_diff_ = 0.0;
  BaselineSource baseline_source_ = BaselineSource::kAuto;
  double baseline_fallback_ = 0.0;
  double stats_period_ = 5.0;

  std::unique_ptr<TrtStereoEngine> engine_;
  std::unique_ptr<StereoRectifier> rectifier_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  // ROS interfaces
  message_filters::Subscriber<Image> left_sub_;
  message_filters::Subscriber<Image> right_sub_;
  std::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
  rclcpp::Subscription<CameraInfo>::SharedPtr left_info_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr right_info_sub_;
  rclcpp::Subscription<Image>::SharedPtr color_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr color_info_sub_;
  rclcpp::Publisher<Image>::SharedPtr depth_pub_;
  rclcpp::Publisher<CameraInfo>::SharedPtr depth_info_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  // shared state
  std::mutex info_mutex_;
  CameraInfo::ConstSharedPtr left_info_;
  CameraInfo::ConstSharedPtr right_info_;

  std::mutex color_mutex_;
  std::deque<Image::ConstSharedPtr> color_frames_;  // recent color images, oldest first
  CameraInfo::ConstSharedPtr color_info_;

  std::mutex frame_mutex_;
  std::condition_variable frame_cv_;
  std::optional<Frame> pending_;
  std::atomic<bool> running_{true};
  std::thread worker_;

  // worker-only state
  cv::Mat rect_left_, rect_right_;
  std::string baseline_origin_;
  double baseline_ = 0.0;
  std::optional<double> tf_baseline_;
  std::optional<StereoRectifier::Extrinsics> extrinsics_;
  rclcpp::Time last_tf_try_{0, 0, RCL_ROS_TIME};
  std::optional<StereoRectifier::Extrinsics> color_extrinsics_;  // color <- left optical
  rclcpp::Time last_color_tf_try_{0, 0, RCL_ROS_TIME};
  std::string color_intrinsics_sig_;  // CameraInfo the cached intrinsics were built from
  cuda::ColorCamera color_intrinsics_;
  std::string last_warning_;

  // statistics
  uint64_t received_ = 0;
  uint64_t dropped_ = 0;
  uint64_t processed_ = 0;
  uint64_t cloud_frames_ = 0;    // clouds published with pointcloud.color.source = camera
  uint64_t colored_frames_ = 0;  // ... of which the color camera was used
  double sum_latency_ms_ = 0.0;
  double sum_gpu_ms_ = 0.0;
  rclcpp::Time stats_start_;
};

}  // namespace las2_ros2
