# test_vla_deploy — 在仿真环境中运行 VLA 模型（OpenVLA + LIBERO）

演示一个 VLA（vision-language-action）模型在机器人仿真环境中的闭环运行，
收集仿真日志、逐回合视频与任务成功率。

## 为什么这样部署（和普通 LM 不同）

| 维度 | 普通 LLM 部署 | 本项目的 VLA 部署 |
|---|---|---|
| 输出 | 文本 token 流 | 7 维连续机器人动作 |
| 解码 | 任意采样 | 固定 7 步贪心；token id `31744..31999` 映射到 256 个动作 bin，再按 `q01/q99` 反归一化 |
| 输入 | 文本 | 单帧 224×224 RGB（DINOv2+SigLIP 双塔，6 通道），处理器在 BOS 后插 256 个图像 token |
| prompt | 自由 | 固定 `In: What action should the robot take to <task>?\nOut:`，并在末尾追加 token 29871 |
| 运行方式 | HTTP 服务常驻 | 进程内批量推理，与环境同步步进（闭环），每次 7 token |

vLLM 0.34 内置了 `OpenVLAForActionPrediction`（无需 remote code、不锁
`transformers==4.40.1`），所以策略与仿真器可以放在同一镜像、同一张 GPU 上，
省掉 HTTP 往返；而官方 HF 路径要求的 `transformers==4.40.1` 与 vLLM 0.34 的
`>=5.16` 无法共存。这是选 vLLM 的实质原因，不只是"能用就用"。

## 仿真环境

LIBERO（`hf-libero==0.1.5`，HuggingFace 维护的分支）：
- 自带 130 个 bddl 任务定义 + 250 个初始状态文件（上游 git 仓库不含）
- 资产来自 `lerobot/libero-assets`（492 MB）
- `OffScreenRenderEnv` 本身就是离屏渲染，容器内无需 X display；agentview 帧直接写 MP4

## 流水线

```
stage0_check.sh    环境/资源/custom 前置检查 → checklists/stage0.md
stage3_inputs.sh   用一台 CPU ECS 把 15 GB 模型 + 资产搬进 OSS（本地不下载大文件）
stage2_build.sh    推 GitHub → ACR 云端构建 → 校验 digest
stage3a_cluster.sh VPC/vSwitch/SG + ACK 集群 + 两个 0 节点节点池（此时零计费）
stage3b_run.sh     PVC/secret → CPU 节点 preflight → GPU probe → 提交 rollout Job
stage3c_watch.sh   轮询 Job → 回收 summary/日志/videos 计数 → 释放 GPU（无论如何）
teardown.sh        全量释放 + 幂等验证
```

关键约束（均为实测踩坑，不是推测）：
- `run-instances` 的密钥参数是 `--biz-key-pair-name`；`--key-pair-name` 被静默丢弃
- 该 VPC 由 ACK 创建，没有默认安全组，必须自建
- ALinux3 自带 python 3.6，`huggingface_hub`/`oss2` 均不可用 → 用 python3.11
- hf-mirror 下 `snapshot_download` 会挂死（进程活着、文件不增长）→ 改用 curl `-C -`
- 远端下载必须 `setsid nohup` 脱离 SSH 会话，否则连接一断 15 GB 重来
- `ossutil ls -s` 的对象数在第 4 列，取第 3 列拿到的是 `is:`
- ACR 同 commit+tag 重复构建会被拒（`BUILD_SAME_BUILD_EXIST_ERROR`），tag 需唯一

## 产物

`oss://bucket-vla-deploy/results/` 下：`summary.json`（成功率/逐任务）、
`videos/*.mp4`（逐回合）、`rollout.log`、`status.json`。

## 已知未验证的风险

vLLM 0.34 的 OpenVLA 加载路径（`TokensPrompt` + `multi_modal_data={"image": PIL}`）
没有官方示例；`15_gpu_probe.yaml` 这个 Job 就是为它准备的探针，通过后才提交全量 rollout。
