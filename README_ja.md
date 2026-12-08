# las2_ros2

[English](README.md) | 日本語

[LiteAnyStereoV2](https://tomtomtommi.github.io/LiteAnyStereoV2/)（LAS2）の TensorRT エンジンでステレオ深度を推定する ROS 2 Humble パッケージです（C++ / CUDA）。

このリポジトリのほぼ全てのコードはClaude Codeによって作成されています。

**センサー非依存**: ノードのコードにはカメラ固有の処理がありません。カメラごとの違いは、すべて `config/` の YAML 1 つにまとめています（入力トピック名、rectify 方式、基線長の取得方法、深度レンジなど）。カメラを切り替えるときは、launch 引数 `config_file` で YAML を選ぶだけです。

現時点で用意している設定は次のとおりです。

| カメラ | `config_file` |
|---|---|
| RealSense D405 | `d405.yaml` |
| RealSense D435i / D435 | `d435i.yaml`（IMU は使わないので D435 にもそのまま使えます） |
| Orbbec Gemini 305 | `gemini305.yaml` |

| 項目 | 内容 |
|---|---|
| 動作環境 | Ubuntu 22.04 / ROS 2 Humble / CUDA 12.9 / TensorRT 10.16 |
| 入力 | 左右画像（`mono8` / `rgb8` / `bgr8` / `rgba8` / `bgra8`）と左右の `CameraInfo` |
| 出力 | 深度画像（`32FC1`［m］または `16UC1`［mm］）、深度用 `CameraInfo`、XYZRGB 点群 |

カメラドライバはこの launch では起動しません。別途起動してください。

## ビルド

```bash
cd <workspace>
source /opt/ros/humble/setup.bash
colcon build --packages-select las2_ros2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

- CUDA アーキテクチャの既定は `86`（RTX 30 系）です。別の GPU では `-DCMAKE_CUDA_ARCHITECTURES=89` のように指定してください。
- TensorRT は apt 版（`libnvinfer-dev`）を自動で検出します。それ以外の場所にある場合は `-DTENSORRT_ROOT=...` を指定してください。

## TensorRT エンジン

エンジンのパスは launch 引数 `engine_path` で渡します（必須）。
エンジンは TensorRT のバージョンと GPU に依存するため、実行する PC 上で作成する必要があります。
公開チェックポイントからの ONNX の書き出しとエンジンへの変換は、[models/README_ja.md](models/README_ja.md) の手順で行えます（S / M / L / H の各サイズに対応）。

- エンジンの入出力は `left`, `right`（0〜255 の RGB。正規化はモデル内で行う）→ `disparity` です。
- 入力画像は、アスペクト比を保ったままエンジンの解像度に縮小し（拡大はしない）、中央に置いて周囲を端の画素でパディングしてから推論します。深度は入力と同じ解像度で返します。
- モノクロ画像（IR）は 3 チャンネルに複製して入力します。
- モデルが扱える視差は、エンジンの解像度で最大 192 画素です。測れる最短距離はおよそ fx × 基線長 ÷ 192 です（fx はエンジンの解像度に縮小した後の値）。例: D405（848×480、基線長 18 mm）は約 4 cm、D435i（848×480、基線長 50 mm）は約 11 cm。

## 起動

ターミナル 1 でカメラドライバを、ターミナル 2 でこのパッケージのノードを起動します。

### ターミナル 1：カメラドライバ

**RealSense D405 / D435i**：realsense-ros の `realsense2_camera` を、左右の IR（infra1 / infra2）を有効にして起動します。

```bash
ros2 launch realsense2_camera rs_launch.py enable_infra1:=true enable_infra2:=true
```

D435i の IR 画像にはプロジェクタのドットパターンが写ります。オフにする場合は、起動中に `ros2 param set /camera/camera depth_module.emitter_enabled 0` を実行します。

**Orbbec Gemini 305**：OrbbecSDK_ROS2 の `orbbec_camera` を、左右カラーのプリセットで起動します。

```bash
ros2 launch orbbec_camera gemini_301_series.launch.py config_file_path:=gemini305_dual_color.yaml
```

Gemini 305 の左右画像は rectify されていないため、ノード内で歪み補正と rectify を行います（`rectify.mode: stereo_rectify`）。左右カメラの位置関係はドライバが配信する TF から取得します。

### ターミナル 2：las2_ros2

`config_file` はカメラに合わせて選びます（冒頭の表を参照）。

```bash
ros2 launch las2_ros2 las2.launch.py config_file:=d405.yaml \
  engine_path:=<las2_ros2 のディレクトリ>/models/engines/las2_m_480x864_fp16.engine
```

### launch 引数

| 引数 | 既定値 | 説明 |
|---|---|---|
| `engine_path` | （必須） | TensorRT エンジンのファイル |
| `config_file` | `d405.yaml` | パラメータ YAML。ファイル名だけならこのパッケージの `config/` から探し、パスならそのファイルを使う |
| `output_namespace` | `las2` | このノードと配信トピックの名前空間 |

### トピック（`output_namespace:=las2` の場合）

| 方向 | トピック | 型 |
|---|---|---|
| 購読 | YAML の `input_topics.left_image`, `input_topics.right_image` | `sensor_msgs/Image` |
| 購読 | YAML の `input_topics.left_camera_info`, `input_topics.right_camera_info` | `sensor_msgs/CameraInfo` |
| 購読 | YAML の `input_topics.color_image`, `input_topics.color_camera_info`（`pointcloud.color.source: camera` のときだけ） | `sensor_msgs/Image`, `sensor_msgs/CameraInfo` |
| 配信 | `/las2/depth/image` | `sensor_msgs/Image`（`32FC1`：無効値 NaN／`16UC1`：無効値 0） |
| 配信 | `/las2/depth/camera_info` | `sensor_msgs/CameraInfo`（rectify 後の左カメラ） |
| 配信 | `/las2/points` | `sensor_msgs/PointCloud2`（organized XYZRGB、購読者がいるときだけ生成） |

推論がカメラのフレームレートに追いつかない場合は、古いフレームを捨てて常に最新のペアを処理します。処理状況（出力レート、ドロップ数、GPU 時間、遅延）は `stats_period` 秒ごとにログへ出力します。

## パラメータ（config/*.yaml）

ノードのパラメータは `engine_path` を除き、すべて YAML で設定します。コード側には既定値がありません。
YAML にキーが欠けていたり型が違っていたりすると、起動時にエラーで止まります。浮動小数点の値は `1.0` のように小数点付きで書いてください。

| パラメータ | 説明 |
|---|---|
| `engine_path` | エンジンファイル。PC ごとに異なるため YAML には書かず、launch 引数で渡します |
| `input_topics.left_image`, `input_topics.right_image` | 購読する左右画像のトピック名（絶対名） |
| `input_topics.left_camera_info`, `input_topics.right_camera_info` | 購読する左右 CameraInfo のトピック名（絶対名） |
| `input_topics.color_image`, `input_topics.color_camera_info` | 点群の色に使うカラーカメラの画像と CameraInfo のトピック名（`pointcloud.color.source: camera` のときだけ使用。それ以外は `""`） |
| `warmup_iterations` | 起動時に行うダミー推論の回数 |
| `rectify.mode` | `none`：入力が rectify 済み（RealSense の `image_rect_raw`）<br>`camera_info`：各 CameraInfo の K, D, R, P で歪み補正と rectify を行う<br>`stereo_rectify`：K, D と、TF から得た左右の外部パラメータを使って `cv::stereoRectify` で R, P を計算する |
| `baseline.source` | `auto`（右 CameraInfo の P[3] → TF → `fallback_m` の順に試す）/ `camera_info` / `tf` / `param` |
| `baseline.fallback_m` | 基線長の予備値［m］（0 なら使わない） |
| `min_depth`, `max_depth` | この範囲外の深度は無効値にする［m］ |
| `remove_invisible` | 右画像の外側に対応点が落ちる画素を無効にする |
| `depth_encoding` | `32FC1` / `16UC1` |
| `publish_pointcloud`, `pointcloud.decimation` | 点群を出力するか、および間引き率 |
| `pointcloud.color.source` | 点群の色の取得元。`left_image`：左の入力画像 / `camera`：別のカラーカメラ（下の「点群の色」を参照） |
| `pointcloud.color.max_time_diff` | `camera` のとき、ステレオ画像とカラー画像の時刻差の上限［s］。超えたフレームは左の入力画像の色を使う |
| `frame_id_override` | 出力の `frame_id`（空なら左画像の `frame_id` を使う） |
| `sync.queue_size`, `sync.slop` | 左右画像の ApproximateTime 同期の設定 |
| `qos.reliability`, `qos.depth` | 購読側の QoS（`best_effort` なら reliable / best_effort どちらの配信側とも接続できる） |
| `stats_period` | 処理状況をログに出す間隔［s］（0 で無効） |

採用した基線長と、その取得元は起動時にログへ出力されます。RealSense（D405 / D435i）の場合は `infra2/camera_info` の P[3] から、Gemini 305 の場合は rectify に使った TF の外部パラメータから取得します。

### 点群の色

点群の各点の色は、`pointcloud.color.source` で選んだ画像から取ります。

| `source` | 色の取り方 | 使う設定 |
|---|---|---|
| `left_image` | 左の入力画像（rectify 後）の同じ画素の色。入力がモノクロなら灰色になる | `gemini305.yaml`（左右カラーのステレオ） |
| `camera` | 点をカラーカメラの画像に投影し、その画素の色を取る。カラーカメラの K, D は CameraInfo から、左カメラとの位置関係は TF から取得する | `d405.yaml`, `d435i.yaml`（IR はモノクロで、カラーは別ストリーム） |

`camera` の場合の動作は次のとおりです。

- カラーカメラに写らない点（画角の外、手前の物体に隠れる点）は削除せず、左の入力画像の色（IR なら灰色）のまま残します。
- カラー画像はステレオ画像と同期させず、時刻が最も近いものを使います。カラーカメラがローリングシャッターの場合（D435i など）や時刻がずれている場合は、動いている物体の色が少しずれることがあります。
- 対応する歪みモデルは `plumb_bob` と `rational_polynomial` です。

### 新しいカメラを追加する

`config/d405.yaml` をコピーし、`input_topics.*`、`rectify.mode`、`baseline.*`、`pointcloud.color.*`、深度レンジを調整します。
`config/` に置いた場合はパッケージを再ビルドすると `config_file:=<ファイル名>` で選べます。任意の場所に置いて `config_file:=/path/to/my.yaml` と指定することもできます。

## ライセンス

このパッケージは MIT License です（`LICENSE`）。
LiteAnyStereoV2 のコードと重みも MIT License です。これらはこのリポジトリには含めず、`models/export_onnx.sh` が上流から取得します。

## 引用

LiteAnyStereoV2 を研究で使う場合は、上流の論文を引用してください（上流の README より）。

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
