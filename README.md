# FeatherOCR · 轻羽 OCR

轻量、离线、零依赖的单行英文与数字识别工具，支持单文件命令行推理与纯浏览器本地运行。

[在线体验](https://mr-addict.github.io/featherocr/) · [下载发行版](https://github.com/MR-Addict/featherocr/releases/latest)

## 特点与性能

- **单文件、零依赖、完全离线**：模型内嵌于单个静态可执行文件中（ARM64 约 9 MB，AMD64 约 13 MB），运行时无需 Python、GPU 或网络连接。
- **低延迟与低内存**：面向轻量 CPU 场景优化，在 Apple Silicon Mac 上单行推理约 15 ms、峰值内存约 16 MB；在浏览器中通过单线程 WebAssembly 运行约 50–60 ms，图片始终留在本地。
- **纯视觉解码与可靠拒识**：采用 `224×64` 单视图纯视觉 CTC 模型，不依赖内置词表，避免词表偏置导致误纠错；保留大小写与前导零，通过完整序列概率校准阈值，在真实无文字背景上保持极低误报。
- **多端覆盖**：同一套模型支持 Linux ARM64（含 OpenWrt 路由器）、Linux AMD64、macOS ARM64，同时提供 ONNX 模型供浏览器端与自定义集成使用。
- **擅长场景**：发光 LED 数码管、机械/电子仪表滚轮数字、设备编号、验证码及自然场景中的清晰英文与数字短串。

## 下载

| 平台 | 架构 | 可执行文件 |
| --- | --- | --- |
| Linux / OpenWrt | ARM64 | [featherocr-linux-arm64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-linux-arm64) |
| Linux | AMD64 / x86_64 | [featherocr-linux-amd64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-linux-amd64) |
| macOS | Apple Silicon | [featherocr-macos-arm64](https://github.com/MR-Addict/featherocr/releases/latest/download/featherocr-macos-arm64) |

用 `uname -m` 确认架构（`aarch64` → ARM64，`x86_64` → AMD64）。建议从[同一 Release](https://github.com/MR-Addict/featherocr/releases/latest) 下载 `SHA256SUMS`，用 `sha256sum` 或 `shasum -a 256` 核对摘要。

## 使用

准备一张已裁剪、方向正确的单行文字图片（不透明 PNG 或 JPEG，≤ 1 MiB，每边 ≤ 2048 px，总像素 ≤ 262144）：

```sh
chmod +x featherocr
./featherocr label.png
./featherocr label.png --json
./featherocr label.png --json --include-candidate
./featherocr - --json < label.jpg
```

默认输出一行文字。`--json` 返回 `text`、`status`、`score`、`elapsed_ms` 和 `rss_kib`；加 `--include-candidate` 可额外查看拒识前的候选 `candidate`（低置信时 `text` 仍为空）。

| 退出码 | 含义 |
| --- | --- |
| 0 | 成功，`status` 为 `ok` |
| 2 | 参数或图片无效 |
| 3 | 模型加载或推理失败 |
| 4 | 未识别到文字或置信度过低（`empty` / `low_confidence`） |

## 适用边界

- 仅识别水平单行 `0–9`、`A–Z`、`a–z`，建议清晰的 2～12 位短串；不自动定位文字或分析版面。
- `score` 仅用于拒识，不能当作识别正确的概率。小数点、负号与分隔符可能丢失，`0/O/o`、`1/I/l` 易混淆，关键业务请结合规则或人工复核。

## 从源码构建

### 原生 CLI

需要 CMake ≥ 3.16、C++17 编译器、Python ≥ 3.9、curl 和 tar。首次构建会自动拉取并校验 [model/manifest.json](model/manifest.json) 指定的模型（含 NCNN 与 ONNX）、NCNN 及 stb_image。

```sh
cmake -S . -B out/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/build -j3
./out/build/featherocr --version
```

在 Apple Silicon Mac 上安装 Zig 0.13.0 后，可用 `python3 tools/build.py all` 构建全部三个平台，`python3 tools/package.py` 生成发布包。

### 网页端与浏览器插件 (`frontend/`)

需要 Node.js、pnpm 及已校验的模型缓存（`out/models/<版本>/`）：

```sh
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend test
pnpm --dir frontend run build:web       # 产物位于 out/web/dist/
pnpm --dir frontend run build:ext       # 产物位于 out/extension/dist/
pnpm --dir frontend run package:ext     # 生成 out/extension/featherocr-extension-<版本>.zip
```

在 Chrome 或 Edge 的扩展管理页面开启开发者模式后，加载 `out/extension/dist/` 即可在本地离线使用验证码识别与辅助填写功能。

## 许可

项目代码采用 [Apache-2.0](LICENSE)。第三方依赖、模型与示例数据条款见 [THIRD_PARTY.md](THIRD_PARTY.md)。
