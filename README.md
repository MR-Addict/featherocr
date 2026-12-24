# FeatherOCR · 轻羽 OCR

面向 OpenWrt ARM64 的离线单行英数字 OCR。目标是在 Redmi AX6S 和 GL.iNet BE3600 上按需运行，同一份模型权重随各平台可执行文件交付。

0.4.0 实验版读取已裁剪的单行英数字词图。输入为不透明 PNG/JPEG（≤ 1 MiB、每边 ≤ 2048、总像素 ≤ 262144）。灰度图经双线性缩放到高 32、宽 16–128，归一化到 [-1, 1] 后补零。

**适用范围**：仅用于单行词图实验，低置信度结果需要人工复核。未实现文字区域检测或文档排版分析。

```sh
featherocr label.png
featherocr - --json < label.jpg
```

退出码：0 成功、2 参数或输入错误、3 模型错误、4 拒识。拒识时 `text` 为空，`status` 区分 `empty` 和 `low_confidence`。JSON 的 `score` 为 CTC 贪心路径各步最大 softmax 值的乘积，包含空白步，不能解释为正确率。`elapsed_ms` 从进入 main 计时，`rss_kib` 为进程峰值内存。推理不联网。

## 无模型构建与测试

使用 CMake ≥ 3.16 和 C++17 编译器。构建产物、虚拟环境、数据、权重和临时测试统一放在本地 `out/` 下，不提交到 Git。重要数据和模型另行备份。

```sh
cmake -S . -B out/core -DCMAKE_BUILD_TYPE=Release
cmake --build out/core
(cd out/core && ctest --output-on-failure)
```

本机构建用 CTest 检查 CLI 帮助和版本。检测到 Python 3 时还会运行评估指标测试；图片清单测试需要 Pillow。临时实验放在 `out/tests/`。

## 复现模型（Apple Silicon 开发机）

```sh
export UV_PROJECT_ENVIRONMENT=out/.venv UV_CACHE_DIR=out/cache
uv venv --python 3.12 out/.venv
uv export --locked --extra train --no-emit-project -o out/requirements.txt
uv pip install --python out/.venv/bin/python --require-hashes --default-index https://mirrors.aliyun.com/pypi/simple/ -r out/requirements.txt
out/.venv/bin/python -B train/fonts.py
out/.venv/bin/python -B train/labels.py
out/.venv/bin/python -B train/scenes.py
out/.venv/bin/python -B tools/check_data.py out/data/samples.jsonl
out/.venv/bin/python -B train/backbone.py
out/.venv/bin/python -B train/train.py
out/.venv/bin/python -B train/export.py
```

已有虚拟环境可跳过 `uv venv`。阿里云不可用时可换用 `https://mirrors.huaweicloud.com/repository/pypi/simple/` 或官方源。首次构建需要联网。合成标签使用 [Google Fonts](https://github.com/google/fonts/tree/main/ofl) 的 SIL OFL 1.1 字体，固定种子 42 和 92。重复运行会覆盖 `out/` 下同名数据和检查点。不同平台不保证训练逐位一致。

使用 [PaddleOCR 英文移动版](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b)（Apache-2.0）作为冻结骨干，调整输入高度和末端池化。ONNX Runtime 预计算训练特征到 `out/v04/`；Mac 默认使用 MPS 训练残差分类层，CTC 损失在 CPU 上计算。导出时合并为一个 63 类图，FP16 存储权重，FP32 运算。上游模型的训练集是否与公开测试集重合无法独立核实。

真实场景来源：[TextOCR](https://textvqa.org/textocr/dataset/)，Singh 等，CVPR 2021，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用 [MiXaiLL76 整理的词图](https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR/tree/26a2f865d6d131fd296ee9984d3d29cfdf887d54/data)，转为灰度 PNG，保留大小写，选取 2–12 位 ASCII 英数字、符合输入尺寸限制的词图并按像素去重。训练分片 1–4 用于训练，其中分片 4 的前 1,500 个合格样本单独留作开发验证。分片 0 用于阈值校准。测试分片未用于训练，但首次评估后调整过校准目标。该版本未提供原图 ID，无法验证近似裁剪是否来自同一张照片。指标仅代表所选子集，不能当作官方榜单成绩。

## 原生程序与交叉编译

训练后在项目根目录执行。NCNN 20261020（BSD-3-Clause 及其第三方声明）与 stb_image（MIT）由构建工具下载并校验，生成文件全部位于 `out/`。本机流程会比较 PyTorch、ONNX Runtime 和 C++ NCNN 的逐样本文本。

```sh
out/.venv/bin/python -B tools/build_ncnn.py
cmake -S . -B out/build -DCMAKE_BUILD_TYPE=Release -DFEATHER_MODEL=ON -DCMAKE_PREFIX_PATH="$PWD/out/deps/host" -DPython3_EXECUTABLE="$PWD/out/.venv/bin/python"
cmake --build out/build -j3
(cd out/build && ctest --output-on-failure)
out/.venv/bin/python -B train/verify.py
out/.venv/bin/python -B tools/report.py calibrate
out/.venv/bin/python -B tools/report.py test
cmake --build out/build -j3
out/.venv/bin/python -B tools/report.py confirm
```

`export.py` 生成无拒识阈值的临时构建。`calibrate` 仅用真实 `cal` 样本，在接受至少 100 张、接受准确率至少 94% 的条件下最大化覆盖率。目标只针对校准集。`test` 在重新编译前用冻结阈值做配对评估。重新编译后 `confirm` 检查 CLI 输出与预期分组指标。报告位于 `out/calibrate.json` 和 `out/test.json`。质量分组使用原图灰度标准差（分界 40）及原图高度（分界 48 像素），两者是独立维度。

OpenWrt 使用 Zig 0.13 编译静态 AArch64 musl 程序。发布时附带依赖许可和校验值。

```sh
uv pip install --target out/deps/zig --default-index https://mirrors.aliyun.com/pypi/simple/ ziglang==0.13.0
out/.venv/bin/python -B tools/build_ncnn.py --arm64
mkdir -p out/arm64
(cd out/arm64 && cmake -S ../.. -B . -DCMAKE_TOOLCHAIN_FILE="$PWD/../../cmake/arm64.cmake" -DCMAKE_BUILD_TYPE=Release -DFEATHER_MODEL=ON -DCMAKE_PREFIX_PATH="$PWD/../deps/arm64")
cmake --build out/arm64 -j2
out/.venv/bin/python -B tools/package.py
```

## 数据清单

清单每行一个 JSON 对象，`path` 相对清单目录，`split` 取 `train`、`val`、`cal` 或 `test`：

```json
{"id":"meter-001","path":"images/001.png","text":"0012","source":"meters","group":"device-1","split":"train"}
```

检查工具拒绝非 ASCII 英数字标签、重复 ID、解码后像素相同的图片，以及同一来源下跨集合的同组样本。输出清单 SHA-256、来源和划分计数、字符分布与缺失字符。数据授权和官方划分须由数据提供者的说明确认。

## 评估外部预测

参考文件和预测文件均为 UTF-8 JSONL。每行一个对象，例如 `{"id":"meter-001","text":"0012"}`。ID 必须唯一，两个文件的 ID 集合必须一致。文字按原样比较，保留前导零与大小写。预测拒识用空字符串表示，参考文字不能为空。

```sh
python3 tools/evaluate.py out/reference.jsonl out/predictions.jsonl
```

输出 `samples`（样本数）、`exact_match`（整串正确比例）、`cer`（总编辑距离除以参考字符总数，可大于 1）、`rejected`（空预测数）。拒识计入错误。工具只评估已有预测，不执行推理。
