# las2_ros2

English | [日本語](README_ja.md)

A ROS 2 Humble package (C++ / CUDA) that estimates stereo depth with a [LiteAnyStereoV2](https://tomtomtommi.github.io/LiteAnyStereoV2/) (LAS2) TensorRT engine.

Almost all of the code in this repository was written by Claude Code.

**Sensor agnostic**: the node code contains nothing specific to a camera. Everything that differs between cameras lives in a single YAML file under `config/` (input topic names, rectification method, how the baseline is obtained, depth range, and so on). To switch cameras, select a YAML file with the launch argument `config_file`.

The following configurations are currently provided.

| Camera | `config_file` |
|---|---|
| RealSense D405 | `d405.yaml` |
| RealSense D435i / D435 | `d435i.yaml` (the IMU is not used, so it also works as is for the D435) |
| Orbbec Gemini 305 | `gemini305.yaml` |

| Item | Details |
|---|---|
| Environment | Ubuntu 22.04 / ROS 2 Humble / CUDA 12.9 / TensorRT 10.16 |
| Input | Left and right images (`mono8` / `rgb8` / `bgr8` / `rgba8` / `bgra8`) and left and right `CameraInfo` |
| Output | Depth image (`32FC1` [m] or `16UC1` [mm]), `CameraInfo` for the depth image, XYZRGB point cloud |

This launch file does not start the camera driver. Start it separately.

## Build

```bash
cd <workspace>
source /opt/ros/humble/setup.bash
colcon build --packages-select las2_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- The default CUDA architecture is `86` (RTX 30 series). For other GPUs, set it with e.g. `-DCMAKE_CUDA_ARCHITECTURES=89`.
- TensorRT from apt (`libnvinfer-dev`) is detected automatically. If it is installed elsewhere, pass `-DTENSORRT_ROOT=...`.

## TensorRT engine

Pass the engine path with the launch argument `engine_path` (required).
An engine depends on the TensorRT version and the GPU, so it must be built on the PC that runs it.
Exporting ONNX from the public checkpoints and converting it to an engine are covered in [models/README.md](models/README.md) (sizes S / M / L / H are supported).

- The engine takes `left` and `right` (RGB in 0–255; normalization is done inside the model) and outputs `disparity`.
- Input images are downscaled to the engine resolution with the aspect ratio preserved (never upscaled), centered, and padded by replicating the edge pixels before inference. Depth is returned at the input resolution.
- Monochrome (IR) images are replicated to 3 channels.
- The model handles disparities up to 192 pixels at the engine resolution. The minimum measurable distance is about fx × baseline ÷ 192, where fx is the value after scaling to the engine resolution. Examples: about 4 cm for the D405 (848×480, 18 mm baseline) and about 11 cm for the D435i (848×480, 50 mm baseline).

## Running

Start the camera driver in terminal 1 and this package's node in terminal 2.

### Terminal 1: camera driver

**RealSense D405 / D435i**: start `realsense2_camera` from realsense-ros with the left and right IR streams (infra1 / infra2) enabled.

```bash
ros2 launch realsense2_camera rs_launch.py enable_infra1:=true enable_infra2:=true
```

The D435i IR images show the projector's dot pattern. To turn it off, run `ros2 param set /camera/camera depth_module.emitter_enabled 0` while the camera is running.

**Orbbec Gemini 305**: start `orbbec_camera` from OrbbecSDK_ROS2 with the dual color preset.

```bash
ros2 launch orbbec_camera gemini_301_series.launch.py config_file_path:=gemini305_dual_color.yaml
```

The Gemini 305 left and right images are not rectified, so the node undistorts and rectifies them (`rectify.mode: stereo_rectify`). The relative pose of the left and right cameras is taken from the TF published by the driver.

### Terminal 2: las2_ros2

Choose `config_file` for your camera (see the table at the top).

```bash
ros2 launch las2_ros2 las2.launch.py config_file:=d405.yaml \
  engine_path:=<las2_ros2 directory>/models/engines/las2_m_480x864_fp16.engine
```

### Launch arguments

| Argument | Default | Description |
|---|---|---|
| `engine_path` | (required) | TensorRT engine file |
| `config_file` | `d405.yaml` | Parameter YAML. A bare file name is looked up in this package's `config/`; a path is used as is |
| `output_namespace` | `las2` | Namespace of this node and its published topics |

### Topics (with `output_namespace:=las2`)

| Direction | Topic | Type |
|---|---|---|
| Subscribe | `input_topics.left_image`, `input_topics.right_image` in the YAML | `sensor_msgs/Image` |
| Subscribe | `input_topics.left_camera_info`, `input_topics.right_camera_info` in the YAML | `sensor_msgs/CameraInfo` |
| Subscribe | `input_topics.color_image`, `input_topics.color_camera_info` in the YAML (only with `pointcloud.color.source: camera`) | `sensor_msgs/Image`, `sensor_msgs/CameraInfo` |
| Publish | `/las2/depth/image` | `sensor_msgs/Image` (`32FC1`: invalid = NaN / `16UC1`: invalid = 0) |
| Publish | `/las2/depth/camera_info` | `sensor_msgs/CameraInfo` (rectified left camera) |
| Publish | `/las2/points` | `sensor_msgs/PointCloud2` (organized XYZRGB, generated only while there is a subscriber) |

If inference cannot keep up with the camera frame rate, old frames are dropped and the latest pair is always processed. Processing statistics (output rate, drop count, GPU time, latency) are logged every `stats_period` seconds.

## Parameters (config/*.yaml)

All node parameters except `engine_path` are set in the YAML. The code has no default values.
If a key is missing from the YAML or has the wrong type, the node stops with an error at startup. Write floating-point values with a decimal point, such as `1.0`.

| Parameter | Description |
|---|---|
| `engine_path` | Engine file. It differs per PC, so it is not written in the YAML but passed as a launch argument |
| `input_topics.left_image`, `input_topics.right_image` | Left and right image topics to subscribe to (absolute names) |
| `input_topics.left_camera_info`, `input_topics.right_camera_info` | Left and right CameraInfo topics to subscribe to (absolute names) |
| `input_topics.color_image`, `input_topics.color_camera_info` | Image and CameraInfo topics of the color camera used to color the point cloud (used only with `pointcloud.color.source: camera`; otherwise `""`) |
| `warmup_iterations` | Number of dummy inferences at startup |
| `rectify.mode` | `none`: the input is already rectified (RealSense `image_rect_raw`)<br>`camera_info`: undistort and rectify with K, D, R, P from each CameraInfo<br>`stereo_rectify`: compute R, P with `cv::stereoRectify` from K, D and the left/right extrinsics from TF |
| `baseline.source` | `auto` (tries right CameraInfo P[3] → TF → `fallback_m` in this order) / `camera_info` / `tf` / `param` |
| `baseline.fallback_m` | Fallback baseline [m] (not used if 0) |
| `min_depth`, `max_depth` | Depths outside this range are set to invalid [m] |
| `remove_invisible` | Invalidate pixels whose match falls outside the right image |
| `depth_encoding` | `32FC1` / `16UC1` |
| `publish_pointcloud`, `pointcloud.decimation` | Whether to publish the point cloud, and its decimation factor |
| `pointcloud.color.source` | Where point colors come from. `left_image`: the left input image / `camera`: a separate color camera (see "Point cloud colors" below) |
| `pointcloud.color.max_time_diff` | With `camera`, the maximum time difference between the stereo and color images [s]. Frames that exceed it use the colors of the left input image |
| `frame_id_override` | Output `frame_id` (if empty, the left image's `frame_id` is used) |
| `sync.queue_size`, `sync.slop` | ApproximateTime synchronization settings for the left and right images |
| `qos.reliability`, `qos.depth` | Subscriber QoS (`best_effort` connects to both reliable and best_effort publishers) |
| `stats_period` | Interval for logging processing statistics [s] (0 disables) |

The baseline in use and where it came from are logged at startup. For RealSense (D405 / D435i) it comes from P[3] of `infra2/camera_info`; for the Gemini 305 it comes from the TF extrinsics used for rectification.

### Point cloud colors

The color of each point is taken from the image selected by `pointcloud.color.source`.

| `source` | How colors are taken | Used by |
|---|---|---|
| `left_image` | Color of the same pixel in the left input image (after rectification). Gray if the input is monochrome | `gemini305.yaml` (color stereo pair) |
| `camera` | Each point is projected into the color camera image and takes that pixel's color. The color camera's K, D come from its CameraInfo, and its pose relative to the left camera comes from TF | `d405.yaml`, `d435i.yaml` (IR is monochrome; color is a separate stream) |

With `camera`:

- Points not visible to the color camera (outside its field of view, or hidden behind closer objects) are not removed; they keep the color of the left input image (gray for IR).
- The color image is not synchronized with the stereo images; the one closest in time is used. If the color camera has a rolling shutter (e.g. the D435i) or the timestamps are offset, colors on moving objects may be slightly off.
- Supported distortion models are `plumb_bob` and `rational_polynomial`.

### Adding a new camera

Copy `config/d405.yaml` and adjust `input_topics.*`, `rectify.mode`, `baseline.*`, `pointcloud.color.*` and the depth range.
If you put it in `config/`, rebuild the package and select it with `config_file:=<file name>`. You can also put it anywhere and pass `config_file:=/path/to/my.yaml`.

## License

This package is licensed under the MIT License (`LICENSE`).
The LiteAnyStereoV2 code and weights are also under the MIT License. They are not included in this repository; `models/export_onnx.sh` fetches them from upstream.

## Citation

If you use LiteAnyStereoV2 in your research, please cite the upstream paper (from the upstream README).

```bibtex
@article{jing2026litestereov2,
      title={Lite Any Stereo V2: Faster and Stronger Efficient Zero-Shot Stereo Matching},
      author={Junpeng Jing and Ronglai Zuo and Zhelun Shen and Shangchen Zhou and Rolandos Alexandros Potamias and Stefanos Zafeiriou and Krystian Mikolajczyk and Jiankang Deng},
      year={2026},
      eprint={2606.24457},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.24457},
}
```
