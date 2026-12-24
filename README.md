# FeatherOCR · 轻羽 OCR

面向 OpenWrt ARM64 的离线单行英数字 OCR。目标是在 Redmi AX6S 和 GL.iNet BE3600 上按需运行，同一份模型权重随各平台可执行文件交付。

当前支持 CLI 帮助、版本查询和离线评估，尚未实现图片识别。

## 本地验证

使用 CMake ≥ 3.16 和 C++17 编译器。构建产物、虚拟环境、数据、权重和临时测试统一放在本地 `out/` 下，不提交到 Git。重要数据和模型另行备份。

```sh
cmake -S . -B out/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/build
(cd out/build && ctest --output-on-failure)
```

本机构建用 CTest 检查 CLI 帮助和版本。检测到 Python 3 时还会运行 `tests/` 中的评估指标回归测试，仅依赖标准库。临时实验放在 `out/tests/`，不参与回归测试。

## 评估外部预测

参考文件和预测文件均为 UTF-8 JSONL。每行一个对象，例如 `{"id":"meter-001","text":"0012"}`。ID 必须唯一，两个文件的 ID 集合必须一致。文字按原样比较，保留前导零与大小写。预测拒识用空字符串表示，参考文字不能为空。

```sh
python3 tools/evaluate.py out/reference.jsonl out/predictions.jsonl
```

输出 `samples`（样本数）、`exact_match`（整串正确比例）、`cer`（总编辑距离除以参考字符总数，可大于 1）、`rejected`（空预测数）。拒识计入错误。工具只评估已有预测，不执行推理。
