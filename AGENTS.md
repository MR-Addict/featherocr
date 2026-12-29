# FeatherOCR 开发规范

## 工程

- 保持单模型、单文件、完全离线推理。运行时不依赖 Python、GPU 或网络。
- 使用 C++17、CMake 和 Python 标准库构建。训练依赖使用 uv 管理。
- 优先采用简单、可验证的实现。新增依赖或抽象前先确认实际需要。
- 支持 Linux ARM64、Linux AMD64 和 macOS ARM64。架构专用代码须隔离。

## 文件

- 唯一忽略目录为 `out/`。缓存、虚拟环境、数据、检查点、生成代码、实验及报告放在其中。
- 不整体删除 `out/`。清理前确认文件可以重建。
- `model/` 只追踪 `manifest.json`，包含版本、固定下载地址和 SHA-256。禁止提交模型、二进制和构建产物。
- 默认校验 `out/models/<版本>/` 缓存，或用 `-DFEATHER_MODEL_DIR=...` 指定本地模型。训练导出用 `-DFEATHER_TRAINING=ON`。
- 远程 GPU 训练与缓存统一放在非主目录隔离路径（不写 `$HOME`），不向 GPU 同步 `out/blind/`；详见 `train/README.md`。
- README 面向用户。开发过程、实验记录和本地环境信息不进入项目文档。

## 验证与交付

- 保留必要的回归测试。提交前运行 `ctest --test-dir out/build --output-on-failure`。
- 训练、开发、校准和盲测按来源照片隔离。盲测前冻结模型和阈值，不根据盲测结果调参。
- 新引入教师蒸馏前须先在 `dev` 集实测教师准确率，按优势域门控使用。
- 模型更新时从同一份资源重建全部目标，在 Mac、两台 OpenWrt 路由器和 AMD64 Linux 上验证。
- `python3 tools/build.py all` 构建三个平台；`python3 tools/package.py` 生成 `out/packages/<版本>/`。正式模型、程序、声明及校验值通过 GitHub Releases 分发。
- `python3 tools/package.py --upx` 单独生成压缩包目录 `out/packages/<版本>-upx/`。默认发布未压缩版，压缩版需重新验证进程启动耗时和内存。
- 核对版本、输出差异、性能、SHA-256 和第三方许可。远程测试使用临时目录，完成后清理。
- 仅在用户明确要求时提交、推送、创建标签或发布 Release。
- 发布顺序：本地提交后先仅推送标签 `v<版本>` 并创建 GitHub Release 上传全部资产，用 `curl -fsIL` 校验 `model/manifest.json` 中 `url` 返回 HTTP 200 后，再推送 `main`（避免 `main` 指向尚未发布的模型导致 CI / Pages 404，也无需加 `[skip ci]`）。
