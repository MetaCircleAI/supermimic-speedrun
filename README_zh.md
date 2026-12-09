# SuperMimic Speedrun

语言：简体中文 | [English](README.md)

一张 H100 最快需要多久，才能让人形机器人学会跟踪 129,487 段人类动作？

**当前纪录：9.72 分钟。**[SuperMimic 论文](https://arxiv.org/abs/2610.28480)的单 H100 训练曲线约需 3 小时达到同等水平，而原始
[Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) 策略在相同工程条件下约需 65 分钟。

![原始 MLP 策略与 Joint 策略跟踪同一段动作的对比](img/tracking.jpg)

本任务是基于 SuperMimic 的 Unitree G1 全身运动跟踪：从仿真中学习可微世界模型，再通过该模型训练策略，跟踪 BONES-SEED 动作库。最终策略只有在全库上的归一化回报严格超过 **0.9363** 才算合格。上图展示了原始 MLP 策略与纪录所用 Joint 策略跟踪同一段动作的效果（来自我们的[博客](https://metacircleai.github.io/better-world-models/)）。

## 规则

- 使用一张 H100 80 GB。新 run 使用 PyPI 的 `unisupermimic==0.2.0` 和 `unisupermimic-g1==0.2.0`，来自
  [Uni-SuperMimic `v0.2.0` 发布版](https://github.com/Motphys/Uni-SuperMimic/releases/tag/v0.2.0)。动作库为包含 129,487 段动作的 BONES-SEED compact library，两个种子均为 1。历史纪录仍属于各自旧技术栈，当前配方不要求逐位复现。
- 策略与世界模型架构、优化器、训练计划、采样、精度和 kernel 均可调整。必须从头训练，不得使用外部数据或预训练权重。
- 计时从 replay prefill 的第一个 simulator step 开始，到最终 checkpoint 写入磁盘结束。允许复用同代码的编译缓存。
- 启动前固定训练长度。只认最终 checkpoint，并在全部 129,487 段动作上评估一次，成绩必须超过 0.9363。

完整约束和编码代理指南见 [AGENTS.md](AGENTS.md)。

## 纪录历史

| # | 纪录时间 | 说明 | 日期 | 日志 | 贡献者 |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 1 | 约 65 分钟 | 基线：Uni-SuperMimic MLP 策略与 Adam 配方（lr 4e-4），使用下述工程优化 | 2026-11-09 | [日志](records/2026-11-09_mlp_baseline/README.md) | Uni-SuperMimic 作者（策略与配方）；工程与计时 @bangzhehuang（MetaCircle AI） |
| 2 | 27.57 分钟 | Joint token 策略，Adam lr 8e-4，2,600 次迭代 | 2026-11-09 | [日志](records/2026-11-09_joint_adam/README.md) | @bangzhehuang（MetaCircle AI） |
| 3 | 16.08 分钟 | 策略与世界模型使用 Muon，lr 1.2e-3，1,600 次迭代 | 2026-11-26 | [日志](records/2026-11-26_joint_muon/README.md) | @bangzhehuang（MetaCircle AI） |
| 4 | **9.72 分钟** | `CFG07` token 策略（相同三节点主干 + `[14, 15]` 分离读出），Muon lr 1.47e-3，1,325 次迭代 | 2026-12-08 | [日志](records/2026-12-08_cfg07_muon/README.md) | @guoshaoyang-pku（MetaCircle AI） |

第 4 项纪录在固定的官方动作库上通过两次独立 H100 评估（0.9382560253 和 0.9382653236）。训练时间来自提交日志；数据等价性、评估证据和加载检查见[维护者审计](records/2026-12-08_cfg07_muon/maintainer/README.md)。

基线时间取较长训练中第一个通过全库评估且超过目标的 checkpoint，时间读自上游 learner 时钟。

## Joint 与 CFG07

原始策略使用 MLP 将未来 10 个参考帧压缩为 32 维表示，再与展平的历史观测一起解码。Joint 策略将 10 个参考帧和 10 个历史帧组成 20 个 token，通过独立投影进行联合注意力计算，分别使用 SwiGLU 精化，再从全部 token 读出动作。参数量为 167 万，而原始 MLP 为 912 万。

历史实现见 [`records/2026-12-08_cfg07_muon/snapshot/code/runtime/policy_dag.py`](records/2026-12-08_cfg07_muon/snapshot/code/runtime/policy_dag.py)。

当前默认配方直接使用上游 `JointTokenPolicy`。本仓还拥有一等下游 CFG07 实现 [`src/supermimic_speedrun/architectures/cfg07.py`](src/supermimic_speedrun/architectures/cfg07.py)：保留 Joint 主干与 `[14, 15]` 分离读出，声明 16 个 Muon 矩阵，并通过 USM-G1 完成训练、checkpoint resume 和评估。对应配方为 [`src/supermimic_speedrun/recipes/cfg07.json`](src/supermimic_speedrun/recipes/cfg07.json)。

新增候选只需增加网络与构造器、完成一次注册，并添加同时包含 `model_spec` 和训练 overrides 的 recipe，无需修改 learner 或 evaluator。

## 工程优化

所有历史纪录均使用 Uni-SuperMimic 的 BF16、`torch.compile`、融合旋转和 no-sync 训练循环，并采用两项不改变训练数学的优化：世界模型更新通过单个 CUDA Graph 执行，有限性检查与遥测集中处理以减少 GPU 等待。后两项纪录还避免从片段末帧采样 reset 状态，因为该帧没有后继 transition。

Uni-SuperMimic 0.2.0 已吸收并扩展这些优化，为 learner 更新、优化器和 collect 阶段提供 CUDA Graph，同时支持设备端统计和异步指标读取。当前配方直接启用这些上游路径。

## 运行当前配方

环境要求：Linux、一张 H100 80 GB、Python 3.12，以及需要接受许可证的
[BONES-SEED 数据集](https://huggingface.co/datasets/bones-studio/seed)。

安装 [uv](https://docs.astral.sh/uv/) 后执行：

```sh
git clone https://github.com/MetaCircleAI/supermimic-speedrun.git
cd supermimic-speedrun
uv sync

# 机器人资产安装在 uv 环境中，BONES-SEED 数据生成到 ./data/
uv run supermimic-speedrun-assets
uv run unisupermimic-boneseed all --workers 16

# 默认：上游 Joint Attention，4,000 次迭代
uv run supermimic-speedrun \
  --motion data/library/bones_seed_compact.pt \
  --output runs/joint-try1

# 下游 CFG07：分离 [14, 15] 读出，1,325 次迭代
uv run supermimic-speedrun \
  --recipe cfg07 \
  --motion data/library/bones_seed_compact.pt \
  --output runs/cfg07-try1

# 开发实验：不执行全库评估，可修改预算和 Hydra 参数
uv run supermimic-speedrun \
  --recipe cfg07 --iterations 8 --eval none \
  --override algo.lr=0.001 --override algo.compile=false \
  --motion data/library/bones_seed_compact.pt \
  --output runs/cfg07-dev
```

`pyproject.toml` 从 PyPI 固定 `unisupermimic==0.2.0` 与 `unisupermimic-g1[mjwarp]==0.2.0`，并选择 CUDA 12.6 的 PyTorch 索引；`uv.lock` 锁定完整环境，无需源码 checkout、archive URL 或 vendored 上游代码。

CLI 会校验两个发行包和动作库哈希（`5d815fd8039c4e4938a6c049935b8d712f81f483116ce69518c8a8298290017a`），按所选 recipe 训练并评估最终 checkpoint。结果位于 `runs/<output>/runs/<run>/`：`training_complete.json` 保存计时，`RECORD.json` 保存成绩。可通过 `TORCHINDUCTOR_CACHE_DIR` 复用编译缓存。

## 提交纪录

提交 PR，新增 `records/<date>_<name>/`，其中包含 README、代码与命令、训练日志、`training_complete.json`、最终 checkpoint 及 SHA256、评估 summary 和 per-clip 结果。

公开 per-clip 结果前运行 `python3 tools/hash_clip_names.py <file>`：BONES-SEED 许可证要求 clip 名称保密，公开结果以名称的 SHA256 为键。若新纪录应成为后续工作的起点，同时更新 `src/supermimic_speedrun/` 中的架构、配方和 harness。详见 [AGENTS.md](AGENTS.md#submission-and-review)。

## 校验历史纪录

```sh
uv run python tools/verify_records.py          # 计时、种子、评估范围和成绩
uv run python tools/verify_records.py --full   # 同时校验权重和 per-clip 结果（需要 jq）
uv run python tools/verify_record_sources.py   # 历史源码归档哈希
```

开发验证使用 `uv run pytest`、`uv run ruff check .` 和 `uv build`。开发 run 可使用 `--eval none`；正式纪录保留默认全库评估，并在启动前冻结 recipe、架构规格、代码身份和训练预算。

评估器在 GPU 上以 float32 计算平均成绩；本地校验使用双精度累加 per-clip 分数，允许最大 0.000001 的差异。

## 仓库结构

```text
src/supermimic_speedrun/  下游架构、配方、训练、评估和运行编排
tests/                    当前实现与历史身份的回归测试
records/                  历史纪录：README、冻结代码、checkpoint 和结果
tools/                    纪录校验和 clip 名称哈希
pyproject.toml, uv.lock   uv 项目与锁定依赖
AGENTS.md                 竞赛约束与编码代理指南
```

## 数据与许可证

训练数据包含 Bones Studio 的 Motion Data（[bones.studio](https://bones.studio/)）。原始数据集的使用受 BONES Motion Capture Dataset License Agreement 约束，本仓库不包含动作数据。

本仓库采用 [Apache License 2.0](LICENSE)。当前训练代码只调用已安装的 Uni-SuperMimic 包，不包含 vendored 上游实现。历史快照保留其各自纪录所需的代码与说明。
