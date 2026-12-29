# GPU 训练与双教师蒸馏

这里只保留可复用的训练、蒸馏与缓存工具。实验脚本、检查点与报告统一放在 `out/`。

## 远程 GPU 目录隔离

在非主目录建立唯一工作根（如 `/var/tmp/featherocr-gpu`），并通过 `env.sh` 重定向全部缓存：

```sh
export GPU_ROOT=/var/tmp/featherocr-gpu
export TMPDIR="$GPU_ROOT/tmp"
export UV_CACHE_DIR="$GPU_ROOT/cache/uv"
export XDG_CACHE_HOME="$GPU_ROOT/cache/xdg"
export TORCH_HOME="$GPU_ROOT/cache/torch"
export HF_HOME="$GPU_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$GPU_ROOT/cache/pip"
export PATH="$GPU_ROOT/bin:$GPU_ROOT/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
```

- 严禁向 GPU 同步 `out/blind/`、`dev`、`cal` 以外的隔离盲测集。
- 训练依赖在国内环境优先使用镜像：
  - PyTorch CUDA（`cu128`）：`--index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128`
  - PyPI：`https://mirrors.aliyun.com/pypi/simple/`

## 双教师离线蒸馏管线

1. **先测准教师再蒸馏**：新教师须先在 `dev` 集实测准确率，按优势域门控使用。
2. **构建 top-k 离线缓存**（`train/build_kd_cache.py`，自动拒绝 `blind`/`dev`/`cal` 清单）：
   ```sh
   python3 train/build_kd_cache.py --teacher parseq --checkpoint <parseq.ts> --manifest <train.jsonl> --out-dir <cache_real>
   python3 train/build_kd_cache.py --teacher ctc-ts --checkpoint <teacher.ts> --manifest <train.jsonl> --out-dir <cache_in_domain>
   ```
3. **训练与融合工具**：
   - `train/distill.py`：`parseq_project_probs`、`dual_teacher_kd_loss`、`parse_source_weights`、`assert_safe_manifest_path`。
   - `train/gpu_utils.py`：`amp_context`（CUDA `bf16`，CTC/GTC/KL 必须留在 `float32`）、`disable_tf32`、`init_from_scratch`（保留 STN `fc2` 零初始化）、`TopKKDCache`、`build_ema_soup`。
   - `train/gtc.py`：训练期 GTC 注意力辅助头，导出前自动剥离，零推理开销。

## 验收与发布

本地回归测试、温度缩放、ONNX/NCNN 导出、冻结盲测与四设备验收规则见仓库根目录 `AGENTS.md`。
