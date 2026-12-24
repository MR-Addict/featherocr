# FeatherOCR · 轻羽 OCR

面向 OpenWrt ARM64 的离线单行英数字 OCR。目标是在 Redmi AX6S 和 GL.iNet BE3600 上按需运行，同一份模型权重随各平台可执行文件交付。

0.5.0 读取已裁剪、正向的单行英数字词图。输入为不透明 PNG/JPEG（≤ 1 MiB、每边 ≤ 2048、总像素 ≤ 262144）。按 BGR 顺序双线性缩放到高 32、宽 12–128，宽度留有 20% 的横向扩展空间，归一化到 [-1, 1] 后补零。

**适用范围**：仅用于单行词图实验，低置信度结果需要人工复核。未实现文字区域检测或文档排版分析。

```sh
featherocr label.png
featherocr - --json < label.jpg
```

退出码：0 成功、2 参数或输入错误、3 模型错误、4 拒识。拒识时 `text` 为空，`status` 区分 `empty` 和 `low_confidence`。CTC 解码保留 24 条路径，合并相同文本并用训练词频重排。首选结果含数字时禁用词频重排。`score` 表示获选文本相对其余候选的得分，经长度调整，仅用于排序和拒识，不能解释为正确率。`elapsed_ms` 从进入 main 计时，`rss_kib` 为进程峰值内存。推理不联网。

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
out/.venv/bin/python -B train/hiertext.py train
out/.venv/bin/python -B train/words.py
out/.venv/bin/python -B train/train.py
out/.venv/bin/python -B train/train.py --adapt focus --epochs 3
out/.venv/bin/python -B train/export.py --checkpoint domain-focus-3
```

已有虚拟环境可跳过 `uv venv`。阿里云不可用时可换用 `https://mirrors.huaweicloud.com/repository/pypi/simple/` 或官方源。首次构建需要联网。合成标签使用 [Google Fonts](https://github.com/google/fonts/tree/main/ofl) 的 SIL OFL 1.1 字体，固定种子 42 和 92。重复运行会覆盖 `out/` 下同名数据和检查点。不同平台不保证训练逐位一致。

使用 [PP-OCRv6 Small](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/tree/b8f84f0b80c529de40b4fbb3544b84fa7233a513)（Apache-2.0）初始化。训练时以高分辨率教师核对标注，不替换原始标签；Mac 默认使用 MPS 更新网络、CPU 计算 CTC 损失。部署只保留一个 63 类 NCNN 图。模型与中间文件位于 `out/models/`、`out/v05/`。上游预训练数据与公开测试集的重合情况无法独立核实。

另用 [HierText](https://github.com/google-research-datasets/hiertext/tree/70b6620b2b112597d8219e11eee9773a1403827c)，Long 等，CVPR 2022，[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。`hiertext.py train` 按原图划分训练、开发验证和阈值校准样本。训练词频来自 HierText 训练照片和 TextOCR 训练分片 1–3，仅收录出现至少 3 次的纯字母词，计数截断到 50。官方 test 在旧版已使用，本版视作开发数据。官方 validation 独立留出，按每张照片一个词评估。摆正使用裁剪标注的几何方向，同时报告轴对齐外接框成绩。两种输入都保留失败样本。首次运行需下载数 GiB 数据。

额外微调对照可分别执行 `train/train.py --refine clean`、`--refine hard`、`--refine focus`，从同一个 `reader.pt` 出发，每组使用 15,000 张图片。`hard` 用教师预测相差一个编辑且路径分数低的样本替换部分容易样本；`focus` 进一步增加混合串和长度至少 8 的样本。`train/export.py --checkpoint NAME` 导出选定组，默认 `reader`。导出后需要重新构建和校准。不要用盲测分片选择组别。

HierText 同域对照使用 `train/train.py --adapt easy`、`--adapt hard`、`--adapt focus`，每组从 `reader.pt` 开始，每轮 17,000 张。首轮分别保存为 `domain-easy.pt`、`domain-hard.pt`、`domain-focus.pt`。后续轮次重新选样并以轮数为后缀保存。本次验收使用 `domain-focus-3`。每轮包含 11,500 个容易样本、2,000 个低分且仅错一个编辑的样本、1,500 个长串、1,000 个有放回抽取的混合串及 1,000 个合成标签。开发和校准照片不参与梯度更新。

真实场景来源：[TextOCR](https://textvqa.org/textocr/dataset/)，Singh 等，CVPR 2021，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。使用 [MiXaiLL76 整理的词图](https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR/tree/26a2f865d6d131fd296ee9984d3d29cfdf887d54/data)，转为灰度 PNG，保留大小写，选取 2–12 位 ASCII 英数字、符合输入尺寸限制的词图并按像素去重。训练分片 1–4 用于训练，其中分片 4 的前 1,500 个合格样本单独留作开发验证。分片 0 用于阈值校准。测试分片未用于训练，但首次评估后调整过校准目标。该版本未提供原图 ID，无法验证近似裁剪是否来自同一张照片。指标仅代表所选子集，不能当作官方榜单成绩。

## 原生程序与交叉编译

训练后在项目根目录执行。NCNN 20261020（BSD-3-Clause 及其第三方声明）与 stb_image（MIT）由构建工具下载并校验，生成文件全部位于 `out/`。本机流程会比较 PyTorch、ONNX Runtime 和 C++ NCNN 的逐样本文本。

```sh
out/.venv/bin/python -B tools/build_ncnn.py
cmake -S . -B out/build -DCMAKE_BUILD_TYPE=Release -DFEATHER_MODEL=ON -DCMAKE_PREFIX_PATH="$PWD/out/deps/host" -DPython3_EXECUTABLE="$PWD/out/.venv/bin/python"
cmake --build out/build -j3
(cd out/build && ctest --output-on-failure)
out/.venv/bin/python -B train/verify.py
out/.venv/bin/python -B tools/benchmark.py calibrate
cmake --build out/build -j3
```

`export.py` 默认生成零阈值配置。`calibrate` 备份原始程序并仅在 `cal` 中平衡覆盖率和接受准确率，生成 `out/models/threshold.h`，必须重新编译。模型使用固定版本 NCNN AArch64 的 BF16 点卷积权重布局和 GELU 查找表，要求 NEON，不支持 x86。更换 NCNN 版本须复核权重排列。四核使用三线程，双核使用两线程。

OpenWrt 使用 Zig 0.13 编译静态 AArch64 musl 程序。发布时附带依赖许可和校验值。

```sh
uv pip install --target out/deps/zig --default-index https://mirrors.aliyun.com/pypi/simple/ ziglang==0.13.0
out/.venv/bin/python -B tools/build_ncnn.py --arm64
mkdir -p out/arm64
(cd out/arm64 && cmake -S ../.. -B . -DCMAKE_TOOLCHAIN_FILE="$PWD/../../cmake/arm64.cmake" -DCMAKE_BUILD_TYPE=Release -DFEATHER_MODEL=ON -DCMAKE_PREFIX_PATH="$PWD/../deps/arm64")
cmake --build out/arm64 -j2
out/.venv/bin/python -B tools/package.py
```

## 验收

本次在 1,669 张独立 HierText validation 照片上每图取一个词，按标注几何方向裁剪。原始整串准确率 80.83%、CER 9.03%，发布件覆盖率 70.22%、接受准确率 97.53%。仅取轴对齐外接框时，四项分别为 76.27%、13.62%、66.33%、97.74%。这些成绩依赖裁剪条件，不能外推到整张照片。上游预训练数据重叠情况未知。

两台设备需要已配置的 SSH 别名。测试通过临时目录运行，自动清理。耗时覆盖进程启动到退出，报告 100 次新进程的 P95 和峰值 RSS。盲测在开发机上运行，冻结清单和预测文件禁止覆盖。

```sh
out/deps/zig/ziglang/zig cc -target aarch64-linux-musl -Os -static -s tools/timer.c -o out/v05/timer
python3 -B tools/device.py openwrt
python3 -B tools/device.py be3600
out/.venv/bin/python -B train/hiertext.py validation
out/.venv/bin/python -B tools/benchmark.py freeze
out/.venv/bin/python -B tools/benchmark.py blind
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
