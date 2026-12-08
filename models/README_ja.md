# モデルの準備

[English](README.md) | 日本語

las2_ros2 で使う TensorRT エンジンを、LiteAnyStereoV2 の公開チェックポイントから作る手順です。
このディレクトリは colcon のビルド対象外です（`COLCON_IGNORE`）。取得・生成したファイル（`.upstream/`、`.venv/`、`checkpoints/`、`onnx/`、`engines/`）は git の管理対象外です。

## 使用するモデル

| 項目 | 内容 |
|---|---|
| モデル | LiteAnyStereoV2（[TomTomTommi/LiteAnyStereo](https://github.com/TomTomTommi/LiteAnyStereo)、重みは [tomtomtommi/LiteAnyStereoV2](https://huggingface.co/tomtomtommi/LiteAnyStereoV2)） |
| ライセンス | MIT（コード・重みとも） |
| サイズ | S / M / L / H（H は反復型） |

`export_onnx.sh` は再現性のため、上流のコミットと Hugging Face のリビジョンを固定して取得します。

## 必要なもの

- [uv](https://docs.astral.sh/uv/getting-started/installation/)（ONNX 書き出し用の Python 環境を `.venv/` に作ります。CPU 版 PyTorch を含めて約 1 GB です。システムの Python には何も入れません）
- `trtexec`（apt の `libnvinfer-bin`）

## 手順

```bash
cd <las2_ros2 のディレクトリ>/models

# 1. ONNX を作成（上流のソースとチェックポイントの取得、Python 環境の作成、書き出し、PyTorch との比較）
./export_onnx.sh m
#   -> onnx/las2_m_480x864.onnx

# 2. TensorRT エンジンに変換（FP16）
./build_engine.sh onnx/las2_m_480x864.onnx
#   -> engines/las2_m_480x864_fp16.engine

# 3. 生成したエンジンを指定して起動
ros2 launch las2_ros2 las2.launch.py \
  engine_path:=<las2_ros2 のディレクトリ>/models/engines/las2_m_480x864_fp16.engine
```

- `export_onnx.sh` の最後に、上流の `verify_onnx.py` が ONNX と PyTorch の出力差を表示します（`allclose(1e-4): True` なら一致）。
- 解像度は `--height` / `--width` で変えられます（32 の倍数）。既定の 480×864 では、D405 / D435i の 848×480 は縮小せずに推論でき、Gemini 305 の 1280×800 は 768×480 に縮小されます。
- エンジンは GPU と TensorRT のバージョンに依存します。実行する PC 上で作成し、GPU や TensorRT を変えたら作り直してください。

## サイズごとの目安

RTX 3060 Laptop GPU / TensorRT 10.16 / FP16 / 480×864 での実測値です。

| サイズ | ONNX | エンジン作成 | ノードの GPU 時間 / フレーム | FP16 と FP32 の視差の差（p99） |
|---|---|---|---|---|
| S | 24 MB | 約 4.5 分 | 9.8 ms | 0.11 px |
| M | 42 MB | 約 4.5 分 | 12.4 ms | 0.08 px |
| L | 109 MB | 約 4.5 分 | 19.6 ms | 0.09 px |
| H | 48 MB | 約 8 分 | 27.5 ms | 0.17 px |

- GPU 時間は 848×480 の mono8 入力で、画像の転送から深度・点群の生成までを含みます（ノードのログの `GPU ... ms`）。
- FP16 と FP32 の差は、同じ入力で TensorRT（FP16）と ONNX Runtime（FP32）の視差を比べたものです。
