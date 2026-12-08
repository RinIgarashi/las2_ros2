#include "las2_ros2/las2_node.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <regex>
#include <sstream>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

namespace las2_ros2
{
namespace
{

/// Expand a leading "~" and ${VAR} / $VAR environment references.
std::string expandPath(std::string path)
{
  if (!path.empty() && path[0] == '~') {
    const char * home = std::getenv("HOME");
    path = std::string(home ? home : "") + path.substr(1);
  }
  static const std::regex env_re(R"(\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*))");
  std::smatch m;
  std::string out;
  auto it = path.cbegin();
  while (std::regex_search(it, path.cend(), m, env_re)) {
    out.append(it, it + m.position(0));
    const std::string name = m[1].matched ? m[1].str() : m[2].str();
    const char * val = std::getenv(name.c_str());
    out += val ? val : "";
    it += m.position(0) + m.length(0);
  }
  out.append(it, path.cend());
  return out;
}

/// Channel layout for supported 8-bit encodings.
std::optional<cuda::ImageLayout> layoutFor(const sensor_msgs::msg::Image & msg)
{
  namespace enc = sensor_msgs::image_encodings;
  cuda::ImageLayout l;
  l.height = static_cast<int>(msg.height);
  l.width = static_cast<int>(msg.width);
  l.step = static_cast<int>(msg.step);
  const std::string & e = msg.encoding;
  if (e == enc::MONO8 || e == enc::TYPE_8UC1) {
    l.channels = 1;
  } else if (e == enc::RGB8) {
    l.channels = 3;
    l.bgr = false;
  } else if (e == enc::BGR8 || e == enc::TYPE_8UC3) {
    l.channels = 3;
    l.bgr = true;
  } else if (e == enc::RGBA8) {
    l.channels = 4;
    l.bgr = false;
  } else if (e == enc::BGRA8 || e == enc::TYPE_8UC4) {
    l.channels = 4;
    l.bgr = true;
  } else {
    return std::nullopt;
  }
  if (l.step < l.width * l.channels || msg.data.size() < static_cast<size_t>(l.step) * l.height) {
    return std::nullopt;
  }
  return l;
}

double toSec(const builtin_interfaces::msg::Time & t)
{
  return static_cast<double>(t.sec) + static_cast<double>(t.nanosec) * 1e-9;
}

/// Pinhole + OpenCV distortion intrinsics of a color camera. Returns an error message for
/// distortion models other than plumb_bob / rational_polynomial.
std::string colorIntrinsics(const sensor_msgs::msg::CameraInfo & ci, cuda::ColorCamera & cam)
{
  const std::string & m = ci.distortion_model;
  if (!ci.d.empty() && m != "plumb_bob" && m != "rational_polynomial") {
    return "unsupported color camera distortion model '" + m +
           "' (supported: plumb_bob, rational_polynomial)";
  }
  if (ci.d.size() > 8) {return "color camera has more than 8 distortion coefficients";}
  if (ci.k[0] <= 0 || ci.k[4] <= 0 || ci.width == 0 || ci.height == 0) {
    return "color CameraInfo has no intrinsics";
  }
  cam.fx = static_cast<float>(ci.k[0]);
  cam.fy = static_cast<float>(ci.k[4]);
  cam.cx = static_cast<float>(ci.k[2]);
  cam.cy = static_cast<float>(ci.k[5]);
  std::vector<double> d(8, 0.0);
  std::copy(ci.d.begin(), ci.d.end(), d.begin());
  for (int i = 0; i < 8; ++i) {cam.dist[i] = static_cast<float>(d[i]);}

  // Largest undistorted radius^2 seen on the image border: points beyond it are outside the
  // image, which also stops the distortion polynomial from folding far points back inside.
  std::vector<cv::Point2f> border;
  const float w = static_cast<float>(ci.width - 1);
  const float h = static_cast<float>(ci.height - 1);
  constexpr int kSteps = 32;
  for (int i = 0; i <= kSteps; ++i) {
    const float s = static_cast<float>(i) / kSteps;
    border.emplace_back(s * w, 0.f);
    border.emplace_back(s * w, h);
    border.emplace_back(0.f, s * h);
    border.emplace_back(w, s * h);
  }
  std::vector<cv::Point2f> norm;
  const cv::Matx33d K(ci.k.data());
  cv::undistortPoints(border, norm, K, d);
  float max_r2 = 0.f;
  for (const auto & q : norm) {max_r2 = std::max(max_r2, q.x * q.x + q.y * q.y);}
  cam.max_r2 = max_r2 * 1.05f;
  return "";
}

rmw_qos_profile_t makeQos(const std::string & reliability, int depth)
{
  rmw_qos_profile_t qos = rmw_qos_profile_sensor_data;
  qos.depth = static_cast<size_t>(std::max(1, depth));
  qos.reliability = reliability == "reliable" ?
    RMW_QOS_POLICY_RELIABILITY_RELIABLE : RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT;
  return qos;
}

}  // namespace

Las2StereoNode::Las2StereoNode(const rclcpp::NodeOptions & options)
: rclcpp::Node("las2_node", options)
{
  declareParameters();

  // ---- engine ----
  if (engine_path_.empty()) {
    throw std::invalid_argument("Parameter 'engine_path' is empty");
  }
  auto logger = get_logger();
  engine_ = std::make_unique<TrtStereoEngine>(
    engine_path_, [logger](int sev, const std::string & msg) {
      if (sev == 0) {
        RCLCPP_ERROR(logger, "%s", msg.c_str());
      } else if (sev == 1) {
        RCLCPP_WARN(logger, "%s", msg.c_str());
      } else {
        RCLCPP_INFO(logger, "%s", msg.c_str());
      }
    });
  const int warmup = static_cast<int>(get_parameter("warmup_iterations").as_int());
  if (warmup > 0) {
    RCLCPP_INFO(get_logger(), "Warming up TensorRT engine (%d iterations)...", warmup);
    engine_->warmup(warmup);
    RCLCPP_INFO(get_logger(), "Warm-up done (last %.1f ms)", engine_->lastGpuMs());
  }

  // ---- rectification / TF ----
  const std::string mode_str = get_parameter("rectify.mode").as_string();
  const auto mode = StereoRectifier::parseMode(mode_str);
  if (!mode) {
    throw std::invalid_argument("rectify.mode must be none|camera_info|stereo_rectify");
  }
  rectifier_ = std::make_unique<StereoRectifier>(*mode);
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  // ---- publishers ----
  const auto pub_qos = rclcpp::QoS(rclcpp::KeepLast(5)).reliable();
  depth_pub_ = create_publisher<Image>("depth/image", pub_qos);
  depth_info_pub_ = create_publisher<CameraInfo>("depth/camera_info", pub_qos);
  if (publish_cloud_) {
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("points", pub_qos);
  }

  // ---- subscribers ----
  const auto qos = makeQos(
    get_parameter("qos.reliability").as_string(),
    static_cast<int>(get_parameter("qos.depth").as_int()));
  const auto info_qos = rclcpp::QoS(rclcpp::QoSInitialization::from_rmw(qos), qos);
  // Input topic names come from the config YAML (input_topics.*), so no remapping is needed.
  auto topic = [this](const std::string & key) {
      return get_parameter("input_topics." + key).as_string();
    };
  left_info_sub_ = create_subscription<CameraInfo>(
    topic("left_camera_info"), info_qos, [this](CameraInfo::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lk(info_mutex_);
      left_info_ = std::move(msg);
    });
  right_info_sub_ = create_subscription<CameraInfo>(
    topic("right_camera_info"), info_qos, [this](CameraInfo::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lk(info_mutex_);
      right_info_ = std::move(msg);
    });

  left_sub_.subscribe(this, topic("left_image"), qos);
  right_sub_.subscribe(this, topic("right_image"), qos);
  sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
    SyncPolicy(static_cast<uint32_t>(get_parameter("sync.queue_size").as_int())),
    left_sub_, right_sub_);
  sync_->setMaxIntervalDuration(
    rclcpp::Duration::from_seconds(get_parameter("sync.slop").as_double()));
  sync_->registerCallback(
    std::bind(&Las2StereoNode::onStereo, this, std::placeholders::_1, std::placeholders::_2));

  std::string points_desc = "off";
  if (publish_cloud_ && color_source_ == ColorSource::kCamera) {
    const std::string color_topic = topic("color_image");
    const std::string color_info_topic = topic("color_camera_info");
    if (color_topic.empty() || color_info_topic.empty()) {
      throw std::invalid_argument(
              "pointcloud.color.source=camera needs input_topics.color_image and "
              "input_topics.color_camera_info");
    }
    color_sub_ = create_subscription<Image>(
      color_topic, rclcpp::QoS(rclcpp::QoSInitialization::from_rmw(qos), qos),
      [this](Image::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lk(color_mutex_);
        const double newest = toSec(msg->header.stamp);
        color_frames_.push_back(std::move(msg));
        // Keep about 1 s of color frames: enough to cover the stereo processing latency.
        while (color_frames_.size() > 64 ||
        (color_frames_.size() > 1 && newest - toSec(color_frames_.front()->header.stamp) > 1.0))
        {
          color_frames_.pop_front();
        }
      });
    color_info_sub_ = create_subscription<CameraInfo>(
      color_info_topic, info_qos, [this](CameraInfo::ConstSharedPtr msg) {
        std::lock_guard<std::mutex> lk(color_mutex_);
        color_info_ = std::move(msg);
      });
    points_desc = "on, colored from " + color_topic;
  } else if (publish_cloud_) {
    points_desc = "on, colored from the left image";
  }

  stats_start_ = now();
  worker_ = std::thread(&Las2StereoNode::workerLoop, this);

  RCLCPP_INFO(
    get_logger(),
    "Ready: model %dx%d, rectify=%s, baseline.source=%s, depth=%s, points=%s. "
    "Subscribing to %s / %s",
    engine_->modelWidth(), engine_->modelHeight(), mode_str.c_str(), get_parameter("baseline.source").as_string().c_str(),
    depth_encoding_.c_str(), points_desc.c_str(),
    left_sub_.getSubscriber()->get_topic_name(), right_sub_.getSubscriber()->get_topic_name());
}

Las2StereoNode::~Las2StereoNode()
{
  running_ = false;
  frame_cv_.notify_all();
  if (worker_.joinable()) {worker_.join();}
}

void Las2StereoNode::declareParameters()
{
  // All parameters are required and have no defaults in code: config/<camera>.yaml is the
  // single source of truth (engine_path comes from the launch argument).
  auto require = [this](const std::string & name, auto type_tag, const std::string & description) {
      using T = decltype(type_tag);
      rcl_interfaces::msg::ParameterDescriptor pd;
      pd.description = description;
      try {
        return declare_parameter<T>(name, pd);
      } catch (const rclcpp::exceptions::UninitializedStaticallyTypedParameterException &) {
        throw std::invalid_argument(
                "Parameter '" + name + "' is not set (add it to the config YAML)");
      } catch (const rclcpp::exceptions::ParameterUninitializedException &) {
        throw std::invalid_argument(
                "Parameter '" + name + "' is not set (add it to the config YAML)");
      } catch (const rclcpp::exceptions::InvalidParameterTypeException & e) {
        throw std::invalid_argument(
                "Parameter '" + name + "' has the wrong type (" + e.what() +
                "); write floating point values with a decimal point, e.g. 1.0");
      }
    };
  const std::string str;
  const double dbl = 0.0;
  const int64_t integer = 0;
  const bool boolean = false;

  engine_path_ = expandPath(
    require("engine_path", str, "TensorRT engine (.engine/.plan). ~ and $VAR are expanded"));
  require("warmup_iterations", integer, "Dummy inferences at startup");
  require("rectify.mode", str, "none | camera_info | stereo_rectify");

  const std::string bs = require("baseline.source", str, "auto | camera_info | tf | param");
  if (bs == "auto") {
    baseline_source_ = BaselineSource::kAuto;
  } else if (bs == "camera_info") {
    baseline_source_ = BaselineSource::kCameraInfo;
  } else if (bs == "tf") {
    baseline_source_ = BaselineSource::kTf;
  } else if (bs == "param") {
    baseline_source_ = BaselineSource::kParam;
  } else {
    throw std::invalid_argument("baseline.source must be auto|camera_info|tf|param");
  }
  baseline_fallback_ = require(
    "baseline.fallback_m", dbl, "Baseline [m] used for source=param or as last resort (0: none)");

  min_depth_ = require("min_depth", dbl, "[m]");
  max_depth_ = require("max_depth", dbl, "[m]");
  remove_invisible_ = require(
    "remove_invisible", boolean, "Invalidate pixels whose match falls outside the right image");
  depth_encoding_ = require("depth_encoding", str, "32FC1 | 16UC1");
  if (depth_encoding_ != "32FC1" && depth_encoding_ != "16UC1") {
    throw std::invalid_argument("depth_encoding must be 32FC1 or 16UC1");
  }
  publish_cloud_ = require("publish_pointcloud", boolean, "Publish organized XYZRGB cloud");
  cloud_decimation_ = static_cast<int>(require("pointcloud.decimation", integer, ">= 1"));
  const std::string cs = require("pointcloud.color.source", str, "left_image | camera");
  if (cs == "left_image") {
    color_source_ = ColorSource::kLeftImage;
  } else if (cs == "camera") {
    color_source_ = ColorSource::kCamera;
  } else {
    throw std::invalid_argument("pointcloud.color.source must be left_image|camera");
  }
  color_max_time_diff_ = require(
    "pointcloud.color.max_time_diff", dbl,
    "Max stamp difference between the stereo pair and the color image [s]");
  require("input_topics.left_image", str, "Left rectified/raw image topic");
  require("input_topics.left_camera_info", str, "Left CameraInfo topic");
  require("input_topics.right_image", str, "Right rectified/raw image topic");
  require("input_topics.right_camera_info", str, "Right CameraInfo topic");
  require("input_topics.color_image", str, "Color image topic (pointcloud.color.source=camera)");
  require(
    "input_topics.color_camera_info", str, "Color CameraInfo topic (pointcloud.color.source=camera)");

  frame_id_override_ = require(
    "frame_id_override", str, "Output frame_id (empty: left image frame_id)");

  require("sync.queue_size", integer, "ApproximateTime queue size");
  require("sync.slop", dbl, "Max stamp difference left/right [s]");
  require("qos.reliability", str, "best_effort | reliable");
  require("qos.depth", integer, "Subscriber queue depth");
  stats_period_ = require("stats_period", dbl, "[s], 0 disables");
}

void Las2StereoNode::onStereo(
  const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right)
{
  {
    std::lock_guard<std::mutex> lk(frame_mutex_);
    ++received_;
    if (pending_) {++dropped_;}  // inference is slower than the camera: keep newest only
    pending_ = Frame{left, right};
  }
  frame_cv_.notify_one();
}

void Las2StereoNode::workerLoop()
{
  while (running_) {
    Frame frame;
    {
      std::unique_lock<std::mutex> lk(frame_mutex_);
      frame_cv_.wait(lk, [this] {return !running_ || pending_.has_value();});
      if (!running_) {break;}
      frame = std::move(*pending_);
      pending_.reset();
    }
    try {
      processFrame(frame);
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "Processing failed: %s", e.what());
    }
  }
}

std::optional<StereoRectifier::Extrinsics> Las2StereoNode::lookupExtrinsics(
  const std::string & left_frame, const std::string & right_frame)
{
  if (left_frame.empty() || right_frame.empty() || left_frame == right_frame) {
    return std::nullopt;
  }
  geometry_msgs::msg::TransformStamped tf;
  try {
    // transform right <- left: X_right = R * X_left + t
    tf = tf_buffer_->lookupTransform(right_frame, left_frame, tf2::TimePointZero);
  } catch (const tf2::TransformException & e) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "TF %s -> %s unavailable: %s",
      left_frame.c_str(), right_frame.c_str(), e.what());
    return std::nullopt;
  }
  const auto & q = tf.transform.rotation;
  const auto & t = tf.transform.translation;
  tf2::Matrix3x3 m(tf2::Quaternion(q.x, q.y, q.z, q.w));
  StereoRectifier::Extrinsics ext;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {ext.R(r, c) = m[r][c];}
  }
  ext.t = cv::Vec3d(t.x, t.y, t.z);
  return ext;
}

std::optional<double> Las2StereoNode::resolveBaseline(
  const CameraInfo & left, const CameraInfo & right, const StereoRectifier::Model & model)
{
  const bool use_info =
    baseline_source_ == BaselineSource::kAuto || baseline_source_ == BaselineSource::kCameraInfo;
  const bool use_tf =
    baseline_source_ == BaselineSource::kAuto || baseline_source_ == BaselineSource::kTf;
  const bool use_param =
    baseline_source_ == BaselineSource::kAuto || baseline_source_ == BaselineSource::kParam;

  std::optional<double> value;
  std::string origin;
  if (use_info && model.baseline > 0) {
    value = model.baseline;
    origin = rectifier_->mode() == StereoRectifier::Mode::kStereoRectify ?
      "stereo_rectify (TF extrinsics)" : "right CameraInfo P[3]";
  }
  if (!value && use_tf) {
    // Camera extrinsics are static: cache the first successful lookup, retry at most 1 Hz.
    if (!tf_baseline_ && (now() - last_tf_try_).seconds() > 1.0) {
      last_tf_try_ = now();
      if (auto ext = lookupExtrinsics(left.header.frame_id, right.header.frame_id)) {
        tf_baseline_ = cv::norm(ext->t);
      }
    }
    if (tf_baseline_) {
      value = tf_baseline_;
      origin = "TF " + left.header.frame_id + " -> " + right.header.frame_id;
    }
  }
  if (!value && use_param && baseline_fallback_ > 0) {
    value = baseline_fallback_;
    origin = "parameter baseline.fallback_m";
  }
  if (!value || *value <= 0) {return std::nullopt;}
  if (origin != baseline_origin_ || std::abs(*value - baseline_) > 1e-6) {
    RCLCPP_INFO(get_logger(), "Stereo baseline = %.6f m (from %s)", *value, origin.c_str());
  }
  baseline_ = *value;
  baseline_origin_ = origin;
  return value;
}

bool Las2StereoNode::prepareColor(
  const builtin_interfaces::msg::Time & stamp, const std::string & left_frame,
  ColorInput & color, Image::ConstSharedPtr & color_msg)
{
  CameraInfo::ConstSharedPtr info;
  double best_dt = std::numeric_limits<double>::infinity();
  double newest_offset = 0.0;  // newest color stamp - stereo stamp
  {
    std::lock_guard<std::mutex> lk(color_mutex_);
    info = color_info_;
    const double t = toSec(stamp);
    if (!color_frames_.empty()) {newest_offset = toSec(color_frames_.back()->header.stamp) - t;}
    for (const auto & m : color_frames_) {
      const double dt = std::abs(toSec(m->header.stamp) - t);
      if (dt < best_dt) {
        best_dt = dt;
        color_msg = m;
      }
    }
  }
  if (!color_msg || !info) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Waiting for color image / camera_info (%s / %s); the cloud uses the left image colors",
      color_sub_->get_topic_name(), color_info_sub_->get_topic_name());
    return false;
  }
  if (best_dt > color_max_time_diff_) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Nearest color image is %.3f s away from the stereo pair (pointcloud.color.max_time_diff "
      "= %.3f; newest color image %+.3f s from the pair); the cloud uses the left image colors",
      best_dt, color_max_time_diff_, newest_offset);
    return false;
  }
  const auto layout = layoutFor(*color_msg);
  if (!layout || layout->width != static_cast<int>(info->width) ||
    layout->height != static_cast<int>(info->height))
  {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Color image (%s, %ux%u) is not a supported encoding or does not match its camera_info "
      "(%ux%u)", color_msg->encoding.c_str(), color_msg->width, color_msg->height, info->width,
      info->height);
    return false;
  }

  // Intrinsics: rebuilt only when the color CameraInfo changes.
  std::ostringstream sig;
  sig.precision(9);
  sig << info->width << 'x' << info->height << info->distortion_model << '|';
  for (double v : info->k) {sig << v << ',';}
  for (double v : info->d) {sig << v << ',';}
  if (sig.str() != color_intrinsics_sig_) {
    cuda::ColorCamera cam;
    const std::string err = colorIntrinsics(*info, cam);
    if (!err.empty()) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "%s", err.c_str());
      return false;
    }
    color_intrinsics_ = cam;
    color_intrinsics_sig_ = sig.str();
    RCLCPP_INFO(
      get_logger(), "Color camera: %ux%u, %s, frame %s", info->width, info->height,
      info->distortion_model.empty() ? "no distortion" : info->distortion_model.c_str(),
      info->header.frame_id.c_str());
  }

  // Extrinsics color <- left optical frame (static: cached after the first lookup).
  if (!color_extrinsics_) {
    if (left_frame == info->header.frame_id) {
      color_extrinsics_ = StereoRectifier::Extrinsics{cv::Matx33d::eye(), cv::Vec3d(0, 0, 0)};
    } else if ((now() - last_color_tf_try_).seconds() > 1.0) {
      last_color_tf_try_ = now();
      color_extrinsics_ = lookupExtrinsics(left_frame, info->header.frame_id);
    }
    if (!color_extrinsics_) {return false;}  // lookupExtrinsics() logs the TF error
  }

  color.camera = color_intrinsics_;
  for (int i = 0; i < 9; ++i) {color.camera.R[i] = static_cast<float>(color_extrinsics_->R.val[i]);}
  for (int i = 0; i < 3; ++i) {color.camera.t[i] = static_cast<float>(color_extrinsics_->t[i]);}
  color.image.data = color_msg->data.data();
  color.image.layout = *layout;
  return true;
}

void Las2StereoNode::processFrame(const Frame & frame)
{
  CameraInfo::ConstSharedPtr li, ri;
  {
    std::lock_guard<std::mutex> lk(info_mutex_);
    li = left_info_;
    ri = right_info_;
  }
  if (!li || !ri) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "Waiting for camera_info (%s / %s)",
      left_info_sub_->get_topic_name(), right_info_sub_->get_topic_name());
    return;
  }

  const auto & lmsg = *frame.left;
  const auto & rmsg = *frame.right;
  const auto ll = layoutFor(lmsg);
  const auto rl = layoutFor(rmsg);
  if (!ll || !rl) {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Unsupported/invalid image encoding (left=%s, right=%s); expected mono8|rgb8|bgr8|rgba8|bgra8",
      lmsg.encoding.c_str(), rmsg.encoding.c_str());
    return;
  }
  if (ll->width != rl->width || ll->height != rl->height || ll->channels != rl->channels) {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 5000, "Left/right images differ in size or encoding");
    return;
  }

  // ---- rectification model ----
  if (rectifier_->needsExtrinsics() && !extrinsics_) {
    // Camera extrinsics are static: look them up once and reuse them.
    extrinsics_ = lookupExtrinsics(li->header.frame_id, ri->header.frame_id);
    if (!extrinsics_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000,
        "rectify.mode=stereo_rectify needs TF between '%s' and '%s'",
        li->header.frame_id.c_str(), ri->header.frame_id.c_str());
      return;
    }
  }
  std::string err;
  if (!rectifier_->configure(*li, *ri, extrinsics_ ? &*extrinsics_ : nullptr, err)) {
    RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Rectification setup failed: %s",
      err.c_str());
    return;
  }
  if (rectifier_->warning() != last_warning_) {
    last_warning_ = rectifier_->warning();
    if (!last_warning_.empty()) {RCLCPP_WARN(get_logger(), "%s", last_warning_.c_str());}
  }
  StereoRectifier::Model model = rectifier_->model();

  const int W = ll->width;
  const int H = ll->height;
  if (W != model.width || H != model.height) {
    if (rectifier_->mode() != StereoRectifier::Mode::kNone) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 5000, "Image %dx%d does not match camera_info %dx%d", W, H,
        model.width, model.height);
      return;
    }
    // Already-rectified input at a different resolution: scale intrinsics accordingly.
    const double sx = static_cast<double>(W) / model.width;
    const double sy = static_cast<double>(H) / model.height;
    model.fx *= sx;
    model.cx *= sx;
    model.fy *= sy;
    model.cy *= sy;
    model.P[0] *= sx;
    model.P[2] *= sx;
    model.P[5] *= sy;
    model.P[6] *= sy;
    model.width = W;
    model.height = H;
    RCLCPP_WARN_ONCE(get_logger(), "Image size differs from camera_info; intrinsics are rescaled");
  }

  const auto baseline = resolveBaseline(*li, *ri, model);
  if (!baseline) {
    RCLCPP_ERROR_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Stereo baseline unknown (source=%s). Set baseline.fallback_m or check camera_info/TF.",
      get_parameter("baseline.source").as_string().c_str());
    return;
  }

  // ---- input images (rectified if requested) ----
  HostImage left_img, right_img;
  left_img.layout = *ll;
  right_img.layout = *rl;
  if (rectifier_->mode() == StereoRectifier::Mode::kNone) {
    left_img.data = lmsg.data.data();
    right_img.data = rmsg.data.data();
  } else {
    const int type = CV_8UC(ll->channels);
    const cv::Mat lm(H, W, type, const_cast<uint8_t *>(lmsg.data.data()), ll->step);
    const cv::Mat rm(H, W, type, const_cast<uint8_t *>(rmsg.data.data()), rl->step);
    rectifier_->rectifyLeft(lm, rect_left_);
    rectifier_->rectifyRight(rm, rect_right_);
    left_img.data = rect_left_.data;
    left_img.layout.step = static_cast<int>(rect_left_.step);
    right_img.data = rect_right_.data;
    right_img.layout.step = static_cast<int>(rect_right_.step);
  }

  StereoParams p;
  p.fx = static_cast<float>(model.fx);
  p.fy = static_cast<float>(model.fy);
  p.cx = static_cast<float>(model.cx);
  p.cy = static_cast<float>(model.cy);
  p.baseline = static_cast<float>(*baseline);
  p.min_depth = static_cast<float>(min_depth_);
  p.max_depth = static_cast<float>(max_depth_);
  p.remove_invisible = remove_invisible_;
  p.cloud_decimation = std::max(1, cloud_decimation_);
  for (int i = 0; i < 9; ++i) {p.cloud_rotation[i] = static_cast<float>(model.rect_to_optical[i]);}

  std_msgs::msg::Header header = lmsg.header;
  if (!frame_id_override_.empty()) {header.frame_id = frame_id_override_;}

  // ---- output messages ----
  auto depth_msg = std::make_unique<Image>();
  depth_msg->header = header;
  depth_msg->height = H;
  depth_msg->width = W;
  depth_msg->encoding = depth_encoding_;
  depth_msg->is_bigendian = false;
  const bool u16 = depth_encoding_ == "16UC1";
  depth_msg->step = W * (u16 ? 2 : 4);
  depth_msg->data.resize(static_cast<size_t>(depth_msg->step) * H);

  StereoOutputs out;
  if (u16) {
    out.depth_u16 = reinterpret_cast<uint16_t *>(depth_msg->data.data());
  } else {
    out.depth_f32 = reinterpret_cast<float *>(depth_msg->data.data());
  }

  std::unique_ptr<sensor_msgs::msg::PointCloud2> cloud_msg;
  const bool want_cloud = publish_cloud_ && cloud_pub_->get_subscription_count() +
    cloud_pub_->get_intra_process_subscription_count() > 0;
  if (want_cloud) {
    cloud_msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
    cloud_msg->header = header;
    cloud_msg->height = (H + p.cloud_decimation - 1) / p.cloud_decimation;
    cloud_msg->width = (W + p.cloud_decimation - 1) / p.cloud_decimation;
    const char * names[4] = {"x", "y", "z", "rgb"};
    for (uint32_t i = 0; i < 4; ++i) {
      sensor_msgs::msg::PointField f;
      f.name = names[i];
      f.offset = 4 * i;
      f.datatype = sensor_msgs::msg::PointField::FLOAT32;
      f.count = 1;
      cloud_msg->fields.push_back(f);
    }
    cloud_msg->is_bigendian = false;
    cloud_msg->point_step = sizeof(cuda::PointXYZRGB);
    cloud_msg->row_step = cloud_msg->point_step * cloud_msg->width;
    cloud_msg->is_dense = false;
    cloud_msg->data.resize(static_cast<size_t>(cloud_msg->row_step) * cloud_msg->height);
    out.cloud = reinterpret_cast<cuda::PointXYZRGB *>(cloud_msg->data.data());
  }

  // The color image is chosen by the engine after inference (see ColorProvider); color_msg
  // keeps it alive until process() has uploaded it.
  ColorInput color;
  Image::ConstSharedPtr color_msg;
  bool use_color = false;
  TrtStereoEngine::ColorProvider color_provider;
  if (want_cloud && color_source_ == ColorSource::kCamera) {
    color_provider = [&]() -> const ColorInput * {
        use_color = prepareColor(lmsg.header.stamp, li->header.frame_id, color, color_msg);
        return use_color ? &color : nullptr;
      };
  }
  engine_->process(left_img, right_img, p, out, color_provider);

  auto info_msg = std::make_unique<CameraInfo>();
  info_msg->header = header;
  info_msg->width = W;
  info_msg->height = H;
  info_msg->distortion_model = "plumb_bob";
  info_msg->d.assign(5, 0.0);
  info_msg->k = {model.P[0], model.P[1], model.P[2], model.P[4], model.P[5], model.P[6],
    model.P[8], model.P[9], model.P[10]};
  info_msg->r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::copy(model.P.begin(), model.P.end(), info_msg->p.begin());

  depth_pub_->publish(std::move(depth_msg));
  depth_info_pub_->publish(std::move(info_msg));
  if (cloud_msg) {cloud_pub_->publish(std::move(cloud_msg));}

  // ---- statistics ----
  ++processed_;
  if (want_cloud && color_source_ == ColorSource::kCamera) {
    ++cloud_frames_;
    if (use_color) {++colored_frames_;}
  }
  sum_gpu_ms_ += engine_->lastGpuMs();
  sum_latency_ms_ += (now() - rclcpp::Time(lmsg.header.stamp, get_clock()->get_clock_type()))
    .seconds() * 1e3;
  const double elapsed = (now() - stats_start_).seconds();
  if (stats_period_ > 0 && elapsed >= stats_period_) {
    uint64_t received, dropped;
    {
      std::lock_guard<std::mutex> lk(frame_mutex_);
      received = received_;
      dropped = dropped_;
      received_ = dropped_ = 0;
    }
    std::string color_stats;
    if (cloud_frames_ > 0) {
      color_stats = ", color camera used in " + std::to_string(colored_frames_) + "/" +
        std::to_string(cloud_frames_) + " clouds";
    }
    RCLCPP_INFO(
      get_logger(),
      "%.1f Hz out (%.1f Hz in, %lu dropped), GPU %.1f ms, latency %.1f ms, baseline %.4f m%s",
      processed_ / elapsed, received / elapsed, static_cast<unsigned long>(dropped),
      sum_gpu_ms_ / processed_, sum_latency_ms_ / processed_, baseline_, color_stats.c_str());
    processed_ = 0;
    cloud_frames_ = colored_frames_ = 0;
    sum_gpu_ms_ = sum_latency_ms_ = 0.0;
    stats_start_ = now();
  }
}

}  // namespace las2_ros2

RCLCPP_COMPONENTS_REGISTER_NODE(las2_ros2::Las2StereoNode)
