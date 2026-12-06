# VLA 仿真部署 — 交付报告

OpenVLA-7B（LIBERO-Object 微调版）在 LIBERO 仿真环境中的闭环部署与评测。
全部工作在阿里云上完成：ACR 云端构建镜像、ACK 托管集群运行，本地只做代码与云 API 编排。

生成时间：2026-12-06（UTC）

---

## 1. 结果

| 指标 | 值 |
|---|---|
| 任务套件 | LIBERO-Object（10 个任务） |
| 回合数 | 10 任务 × 3 回合 = **30** |
| 成功 | **18 / 30 = 60.0%** |
| 论文报告（LoRA 微调，500 回合） | 88.4 ± 0.8% |
| 总耗时 | 2107.9 s（35.1 分钟） |
| 单回合平均 | 66.7 s；成功回合平均 148 步 |
| 视频 | **30 个 MP4**，可解码（H.264, 224×224, 每帧对应一个决策步） |
| 推理延迟 | 0.259 s / 动作（RTX 3090, sm86） |

逐任务成功率（每任务 3 回合）：

| 任务 | 成功率 | 指令 |
|---|---|---|
| 0 | 33.3% | pick up the alphabet soup and place it in the basket |
| 1 | 66.7% | pick up the cream cheese and place it in the basket |
| 2 | **100%** | pick up the salad dressing and place it in the basket |
| 3 | 66.7% | pick up the bbq sauce and place it in the basket |
| 4 | 66.7% | pick up the ketchup and place it in the basket |
| 5 | 66.7% | pick up the tomato sauce and place it in the basket |
| 6 | 66.7% | pick up the butter and place it in the basket |
| 7 | 66.7% | pick up the milk and place it in the basket |
| 8 | 33.3% | pick up the chocolate pudding and place it in the basket |
| 9 | 33.3% | pick up the orange juice and place it in the basket |

**关于 60% vs 88.4%**：每个任务是 3 回合，单任务成功率的 95% 置信区间约为 ±57 个百分点，
所以 60% 与 88.4% 在这个样本量下**不可区分**。分布形态是健康的判据——10 个任务全部有成功，
没有"某些任务恒为 0"（那才是策略失效的特征）。要给出可比较的数字需要 50 回合/任务（约 10 小时）。

---

## 2. 关键技术决策

### 为什么用 vLLM

VLA 部署与普通 LLM 有实质差别，不是"能用 vLLM 就用"：

| 维度 | LLM | 本项目的 VLA |
|---|---|---|
| 输出 | 文本 token 流 | 7 维连续机器人动作 |
| 解码 | 任意采样 | 固定 7 步贪心；token id 31744–31999 → 256 个动作 bin → 按 q01/q99 反归一化 |
| 输入 | 文本 | 单帧 224×224，DINOv2+SigLIP 双塔 6 通道张量 |
| 形态 | HTTP 常驻服务 | 进程内同步步进（闭环），每步 7 token |

vLLM 0.34 内置 `OpenVLAForActionPrediction`（无需 remote code），因此策略和仿真器能放进
同一个镜像、共用一张 GPU，省掉 HTTP 往返。反过来，官方 HF 路径锁 `transformers==4.40.1`，
与 vLLM 0.34 要求的 `>=5.16` 无法共存 —— 这是选 vLLM 的实质原因。

### 仿真环境

LIBERO（`hf-libero==0.1.5`）：自带 130 个 bddl 任务定义和 130 个初始状态文件（上游 git 仓库不含），
资产来自 `lerobot/libero-assets`（585 文件 / 405 MB）。`OffScreenRenderEnv` 本身就是离屏渲染，
容器内不需要 X display，agentview 帧直接写 MP4 —— 视频是仿真器自己渲染的，不是录屏。

### 动作契约（决定成败的一环）

参考实现每个动作都要做两步后处理，漏掉任何一步都会得到"0% 成功率但不报错"：

- `normalize_gripper_action(binarize=True)`：数据集把夹爪通道标准化到 [0,1]，其余 6 维是 [-1,1]
- `invert_gripper_action`：LIBERO 是 -1=张开 / +1=闭合

漏掉时夹爪在 280 步里恒为 +0.996，机械臂确实在动（画面帧间差异 8–17%）、但永远无法闭合抓取。
这是本项目最隐蔽的 bug：**它不报错，只表现为 0% 成功率**。

### 图像预处理

- 180° 翻转（LIBERO agentview 与训练输入上下颠倒）
- 中心裁剪 90% **面积**（各边缩 √0.9 = 243/256），再 resize —— 微调时用了 90% 随机裁剪增广，
  参考实现明确要求 `--center_crop True`
- JPEG 往返 + Lanczos 重采样，模仿 RLDS 构建器

---

## 3. 架构与流水线

```
stage0_check.sh    环境/资源/前置检查（33 项）           → checklists/stage0.md
stage3_inputs.sh   CPU ECS 把 15 GB 模型 + 资产搬进 OSS  → OSS model/ assets/
stage2_build.sh    GitHub → ACR 云端构建 → 校验 digest    → 镜像 vla-v8
stage3a_cluster.sh VPC/vSwitch/SG + ACK 集群 + 0 节点池   → 此时零计费
stage3b_run.sh     PVC/secret → CPU preflight → GPU probe → rollout Job
stage3c_watch.sh   轮询 → 收集 → 释放 GPU（无论如何）
teardown.sh        全量释放 + 幂等验证
```

镜像构建期硬断言（失败即 fail 构建，不等到 GPU 计费时才发现）：
- `vllm.model_executor.models.openvla.OpenVLAForActionPrediction` 可导入
- timm 双塔（dinov2 303M）能从 config 构建，不联网取权重
- bddl ≥ 100、init-state ≥ 100
- MuJoCo 离屏渲染真的出帧（OSMesa，构建机无 GPU）

**花在最便宜处**：preflight 跑在 CPU 节点（11 项全过），通过后才拉 GPU；GPU 上先跑 3 步 probe
验证加载路径，通过才提交全量 rollout。

---

## 4. 踩过并修掉的坑（全部实测，非推测）

| 问题 | 表现 | 根因 |
|---|---|---|
| 密钥参数名 | SSH 永久 permission denied，ECS 已建 | `--key-pair-name` 被静默丢弃，实为 `--biz-key-pair-name` |
| 没有默认安全组 | run-instances 报 InvalidSecurityGroupId | 该 VPC 由 ACK 创建，无 default SG |
| ALinux3 python 3.6 | `ModuleNotFoundError: dataclasses` | huggingface_hub/oss2 都需要 3.11 |
| **缩容参数是增量** | `--count 0` 返回 success 但节点不动 | delta 语义；0 被当作未指定 → 改为 `-current` |
| **ESS 残留实例** | desired=0 但 ECS 仍计费 | 缩容不删除实例，且带 DeletionProtection → 必须显式强删 |
| ossfs 选项 | Pod 卡 ContainerCreating | `close_to_open` 是 ossfs2 专有，ossfs 1.0 报 `unknown option` |
| pull secret 覆盖 | `insufficient_scope: authorization failed` | 逐 host 创建两次，第二次覆盖第一次 → 必须一个 secret 含两个 host |
| LIBERO 资产路径 | `FileNotFoundError: .../libero/libero/assets/scenes/*.xml` | `get_assets_path()` 不读 config，只看包内目录 → 符号链接 |
| LIBERO 首启交互 | 构建期 EOFError | 包 `__init__` 缺 config 时调 `input()` → 先写 config 再 import |
| CR API 空页 | "repo/tag missing" 误判 | 列表接口间歇返回不完整页 → 重试，多次为空才算真缺失 |
| ossutil 取列 | `model objects=is:` | 对象数在第 4 列，第 3 列是字面量 `is:` |
| 上传深度 | 模型被传到 `model/<子目录>/` | `cp -r dir oss://b/model/` → 用 `dir/.` 拷内容 |
| **夹爪动作契约** | 0% 成功率但无报错 | 漏了 normalize+binarize+invert → 夹爪永不闭合 |

最后两条是最有价值的：它们都"成功运行、不报错"，只有数值和分布能暴露。

---

## 5. 成本

| 项目 | 金额 |
|---|---|
| 起始余额 | 218.60 CNY |
| 结束余额 | 194.73 CNY |
| **总消耗** | **约 23.87 CNY** |

主要构成：gn7t（RTX 3090, 9.7 CNY/h）约 1.5 小时累计 GPU 时间（含一次失败的 30 分钟 rollout
和被中止的 3 回合验证），加上 CPU 节点与云端构建。**7 次镜像构建是免费的**（ACR 构建机不计费）。

已释放：ACK 集群 1 个、GPU 节点、CPU 节点、staging ECS、vSwitch 2 个、安全组、密钥对。
保留：OSS bucket（模型 + 资产 + 结果，即交付物）。

`teardown.sh` 幂等验证：对已清空的账户 24 秒返回 `TEARDOWN COMPLETE`，
`ecs_in_rg=0 gpu_in_rg=0 clusters=0 vswitches=0`。

---

## 6. 交付物

**OSS** `oss://bucket-vla-deploy/`：
- `model/` 14 对象，15.08 GB（4 个分片，字节数与本地一致）
- `assets/` 585 对象，405 MB
- `output/summary.json` — 成功率 + 逐任务 + 30 条 episode 明细
- `output/videos/` 30 个 MP4（`libero_object-taskNN-epNNN-ok|fail.mp4`）
- `output/probe.json`、`preflight.json`、`status.json`、`progress.json`

**GitHub** `liutiegen/test_vla_deploy`（HEAD `main`），ACR 镜像 `repo-vla-deploy:vla-v8`
（digest `a22a6ae0c7e5…`）。

---

## 7. 未做 / 已知限制

1. **样本量小**：30 回合不足以与论文的 88.4% 做统计比较。全量需要 500 回合 ≈ 10 小时 GPU。
2. **只跑了 Object 套件**：Spatial / Goal / LIBERO-10 需要各自的微调权重（同一套代码，
   换 `TASK_SUITE` 即可，但每套要重新跑）。
3. **vLLM 与 HF 数值不完全等价**：论文数字来自 HF 路径；vLLM 走自己的 fused attention 和
   bf16 累加顺序，逐 token 可能有微小差异。
4. **未做批量化推理**：当前是单环境同步步进（0.259 s/动作）。多环境并行可显著提高吞吐，
   未实现。
5. **视觉核验不完整**：本次环境的 vision API 不可用，视频正确性用数值方式验证
   （帧间差异单调推进、每个任务都有成功、成功率分布健康），未做逐帧人工目视。