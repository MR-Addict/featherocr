# FeatherOCR · 轻羽 OCR

离线识别单行英文字母和数字，区分大小写，保留前导零。每个可执行文件都内嵌模型，运行时无需 Python、GPU 或网络。v0.9.0 改为 `224×32` 单视图纯视觉 CTC 模型并优化解码与 AMD64 运行库，在保持识别准确率的同时降低延迟和体积，延续对发光数码管、场景数字和实拍仪表的支持并保持真实无文字背景零误报。

## 下载

| 系统 | 架构 | 可执行文件 |
| --- | --- | --- |
| Linux / OpenWrt | ARM64 | [featherocr-linux-arm64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-linux-arm64) |
| Linux | AMD64 / x86_64 | [featherocr-linux-amd64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-linux-amd64) |
| macOS | Apple Silicon | [featherocr-macos-arm64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-macos-arm64) |

用 `uname -m` 查看架构。`aarch64` 对应 ARM64，`x86_64` 对应 AMD64。请从[同一版本](https://github.com/MR-Addict/featherocr/releases/tag/v0.9.0)下载可执行文件和 `SHA256SUMS`。在改名前用 `sha256sum featherocr-linux-arm64` 或 `shasum -a 256 featherocr-macos-arm64` 核对对应文件的摘要。直接运行只需一个可执行文件。

## 使用

将下载的文件命名为 `featherocr`，准备一张已裁剪、方向正确的单行文字图片。支持不透明 PNG 和 JPEG，文件不超过 1 MiB，每边不超过 2048 像素，总像素不超过 262144。程序不自动定位文字或分析文档版面。

```sh
chmod +x featherocr
./featherocr label.png
./featherocr label.png --json
./featherocr label.png --json --include-candidate
./featherocr - --json < label.jpg
```

默认输出一行文字。`--json` 返回 `text`、`status`、`score`、耗时 `elapsed_ms` 和峰值内存 `rss_kib`。`score` 用于拒识，不能当作识别正确的概率。

需要人工复核时可在 `--json` 后加 `--include-candidate`。额外的 `candidate` 字段保留拒识前的候选文字。低置信时 `text` 仍为空，退出码仍为 4。自动处理仅在退出码为 0 且 `status` 为 `ok` 时使用 `text`，不要用 `candidate` 自动填补拒识结果。

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功，`status` 为 `ok` |
| 2 | 参数或图片无效 |
| 3 | 模型加载或推理失败 |
| 4 | 未识别到文字或置信度过低，`text` 为空，`status` 为 `empty` 或 `low_confidence` |

## 适用范围与限制

- 请先摆正文字并紧贴整行裁剪，保留完整笔画。建议使用清晰的 2～12 位短串。竖排、反向、弯曲、反光、模糊及特殊字体可能误识或漏字。
- 只输出 `0–9`、`A–Z`、`a–z`。小数点、负号和分隔符可能丢失。`0/O/o`、`1/I/l` 容易混淆，仪表和设备编号即使返回 `ok` 也可能读错，请结合业务规则或人工复核。
- 相较 v0.6.0，改为单视图纯视觉 CTC 推理，仅以完整序列概率作为拒识分数 `score`，移除内置词表与双视图逻辑，文件更小、推理更快；v0.9.0 起输入尺寸为 `224×32`。不同 CPU 的浮点计算存在微小差异，升级时请使用目标设备和实际图片验证，不要沿用旧版自定义分数阈值。

## 从源码构建

需要 CMake ≥ 3.16、C++17 编译器、Python ≥ 3.9、curl 和 tar。首次构建会下载并校验 [固定版本模型](model/manifest.json)、NCNN 和 stb_image，无需训练。

```sh
cmake -S . -B out/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/build -j3
./out/build/featherocr --version
```

模型缓存位于 `out/models/<版本>/`。若构建依赖已就绪，可预先解压对应 [Release](https://github.com/MR-Addict/featherocr/releases) 的 `featherocr-model.tar.gz`，配置时加 `-DFEATHER_MODEL_DIR=/path/to/model` 离线构建。

在 Apple Silicon Mac 上安装 Zig 0.13.0 后，可用 `python3 tools/build.py all` 构建三个平台，或将 `all` 替换为 `linux-arm64`、`linux-amd64`、`macos-arm64`。产物位于 `out/<平台>/featherocr`。

安装 [UPX](https://upx.github.io/) 后，运行 `python3 tools/build.py all --upx` 可额外生成 `out/linux-*/featherocr.upx`。macOS 保留原文件。压缩版每次启动都要解压，频繁调用时建议使用原版。

## 许可

项目代码采用 [Apache-2.0](LICENSE)。模型、词频数据、依赖和二进制的第三方条款见 [第三方声明](THIRD_PARTY.md)。
