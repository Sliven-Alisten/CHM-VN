# CHM-VN：基于因果历史建模与物理数据一致性的 MRI 逐帧重建

基于 [CineVN](https://github.com/marcvornehm/CineVN) 的展开式重建框架与 [TURTLE](https://github.com/Ascend-Research/Turtle) 的因果历史建模思想，CHM-VN 利用已完成重建的历史帧辅助当前帧恢复。本文为新版设计规范；当前实现已通过单元与冒烟测试，正式全量训练尚未运行。

## 1. 整体架构

- U-Net 输入和输出均为单通道幅度图 `[B,1,H,W]`，不拼接多帧，不预测复数残差或相位。
- 默认 10 个 Cascade，每级仅在 Bottleneck 放置一个独立 CHM；共享空间编码器，解码器按级独立。
- CHM 由局部 State Align、Temporal Router 和 Confidence Gate 组成。
- FIFO 保存过去两帧最终重建的 Bottleneck 特征，而非各级 Pre-DC 特征。
- 每级执行 5 步复数 CG，正则化权重固定为 0.1。

```text
当前测量 y_t → SENSE adjoint → x_t^0
    ↓ 每个 Cascade（共 10 级）
幅度归一化 → Shared Encoder → Bottleneck CHM ← History FIFO
                                  ↓
                 Decoder + 当前帧 skip features
                                  ↓
             单通道幅度残差 → 恢复尺度 → 保持相位
                                  ↓
                      CG Data Consistency (5 steps)
                                  ↓
                            x_t^{k+1}
    ↓ 最后一级完成
最终重建 x_t^K → Shared Encoder → detach → FIFO 写入一次
```

## 2. 数学定义

### 2.1 单通道历史条件重建

令当前测量为 $y_t$，SENSE 算子为 $A_t$，初始化 $x_t^0=A_t^Hy_t$。尺度只由当前测量决定，按样本归约空间维度并停止梯度：

```math
s_t=\max(\operatorname{RMS}(|A_t^Hy_t|),10^{-6}).
```

第 $k$ 级的幅度残差预测为：

```math
\begin{aligned}
m_t^k&=|x_t^k|,\\
(F_t^k,\mathrm{Skip}_t^k)&=E(m_t^k/s_t),\\
\widetilde F_t^k&=\mathrm{CHM}_k(F_t^k,H_t^k),\\
\Delta m_t^k&=s_tD_k(\widetilde F_t^k,\mathrm{Skip}_t^k),\\
z_t^k&=\max(m_t^k+\Delta m_t^k,0)\odot\frac{x_t^k}{|x_t^k|+\epsilon}.
\end{aligned}
```

归一化仅作用于网络幅度输入输出；SENSE、CG 和 k-space 残差保持原始物理尺度。无历史或关闭 CHM 时，融合严格退化为恒等映射。

### 2.2 物理数据一致性

```math
A_t(x)=M_t\odot\mathcal F(S_t\odot x),\qquad
A_t^H(y)=\sum_c\overline{S_{t,c}}\odot\mathcal F^{-1}(M_t\odot y_c).
```

FFT/IFFT 使用中心化正交归一化，仅作用于 H、W。每级求解：

```math
x_t^{k+1}\approx\arg\min_u\frac12\|A_tu-y_t\|_2^2+\frac{0.1}{2}\|u-z_t^k\|_2^2.
```

```math
(A_t^HA_t+0.1I)u=A_t^Hy_t+0.1z_t^k.
```

以 $z_t^k$ 初始化，执行最多 5 次 CG（已收敛样本可提前停止）。固定系数 0.1，不使用可学习 rho、Softplus 或逐级 lambda 参数。CG 使用 complex64、逐样本实部 Hermitian 内积、有限值和正曲率检查，保留当前帧计算图。记录线性系统相对残差，与最终测量残差区分。

## 3. 网络结构

### 3.1 Historyless U-Net

通道固定为 `1→16→24→32→48→32→24→16→1`。示例尺寸如下（省略 batch）：

| 层级 | 操作 | C×H×W |
|---|---|---|
| Input | 归一化幅度 | 1×448×256 |
| Stem | Conv 3×3 | 16×448×256 |
| Down1 | stride 2 | 24×224×128 |
| Down2 | stride 2 | 32×112×64 |
| Down3 | stride 2 | 48×56×32 |
| Backbone | 两个双卷积残差块 | 48×56×32 |
| CHM | 局部历史融合 | 48×56×32 |
| Up1 | 上采样、skip 融合 | 32×112×64 |
| Up2 | 上采样、skip 融合 | 24×224×128 |
| Up3 | 上采样、skip 融合 | 16×448×256 |
| Head | 1×1 线性卷积 | 1×448×256 |

卷积默认 3×3、padding=1，GroupNorm 分组整除通道数，SiLU 激活。双线性上采样对齐实际 skip 尺寸，`align_corners=False`。输出头不使用非负激活，非负约束在残差相加后执行。除 Bottleneck 外不读取历史。

### 3.2 Local State Align

每级使用独立历史投影 $P_k$ 和 Q/K/V 投影。将当前特征与投影后的历史特征划分为不重叠 3×3 patch。每个 Query 在每个历史帧对应位置周围 5×5 patch 网格内检索，最多 25 个候选，保留有效 Top-3。

```math
s_{i,n,q}=\langle Q_n,K_{i,q}\rangle/\sqrt d,\qquad
\widehat V_{i,n}=\sum_{q\in\mathrm{Top3}(s)}\mathrm{softmax}_q(s)V_{i,q}.
```

其中 n 为当前 patch 位置，q 为局部候选位置，i 为历史帧。先屏蔽越界和无效历史，再选择 Top-k；有效候选不足时使用实际数量。正常前向仅 gather 局部候选，不构造全局 N×N 矩阵。

**Padding：** Bottleneck 高宽向上补齐到 3 的倍数，56×32 补为 57×33，得到 19×11 个 patch。保留部分有效的边缘 patch，完全无效候选屏蔽；Q/K 相似度仅使用双方有效元素（按有效维度缩放），V 的 padding 元素置零，聚合时按有效贡献归一化，避免边缘被零填充稀释。无有效贡献时输出零历史增量。还原后裁剪至原 Bottleneck 尺寸。不得裁掉原始 MRI 边缘。

### 3.3 Temporal Router

空间对齐完成后，只在相同 patch 位置的历史帧维度执行路由：

```math
a_{i,n}=\mathrm{softmax}_i(q_n^\top k_{i,n}/\sqrt d+b_i),\qquad
G_n=\sum_i a_{i,n}v_{i,n}.
```

屏蔽无效历史；全无效时旁路。复杂度为 O(LND)，不含局部对齐。禁止再次全局空间检索；不保留旧全局 FHR 实现。

### 3.4 Confidence Gate

将历史聚合还原为空间特征并投影为 U，使用轻量门控：

```math
U=W_O G,\quad g=\sigma(\mathrm{Conv}_{1\times1}(\mathrm{SiLU}(\mathrm{Conv}_{1\times1}([F,U,|F-U|])))),\quad
\widetilde F=F+\alpha_k g\odot U.
```

门控输出 `[B,1,H_b,W_b]`，每级独立可学习 alpha，初始化 0.01。alpha 不是 CG 权重。各级 CHM 的投影、路由和门控参数独立。无有效历史时严格返回 F。仅显式请求时返回调试注意力，不在正常前向收集大矩阵。

## 4. 历史状态与前向接口

每帧最终 CG 完成后，复用共享编码器生成历史特征：

```math
B_t=\operatorname{detach}(E_{\rm bottleneck}(|x_t^K|/s_t)),\qquad
H_t^k=\{P_k(B_\tau):\max(0,t-L)\le\tau<t\},\quad L=2.
```

FIFO 项保存 frame_id、sequence_id 和一份 Bottleneck 特征。共享编码器通过当前帧路径获得梯度，历史写入使用 no_grad。所有 Cascade 读取同一历史快照，最终仅写入一次；无效帧不入队，切换序列清空，各 batch 样本状态独立。关闭 CHM 时跳过历史计算。默认且唯一跨帧训练策略为 detach，不实现 TBPTT 或旧 per-cascade memory。

```python
# 示意接口；实际签名沿用项目接口
A, AH = build_sense_operators(mask_t, sens_t)
ahy = AH(y_t)
x = ahy
scale = ahy.abs().square().mean((-2, -1), keepdim=True).sqrt()
scale = scale.clamp_min(1e-6).detach().unsqueeze(1)
for k in range(num_cascades):
    mag = x.abs().unsqueeze(1)
    feat, skips = shared_encoder(mag / scale)
    if use_chm:
        feat = chm[k](feat, state)  # 内部独立历史投影
    delta = decoders[k](feat, skips) * scale
    z = (mag + delta).clamp_min(0)[:, 0] * x / (x.abs() + eps)
    x = complex_cg(lambda v: AH(A(v)) + 0.1*v,
                   ahy + 0.1*z, x0=z, steps=5)
if use_chm and valid:
    with torch.no_grad():
        memory, _ = shared_encoder(x.abs().unsqueeze(1) / scale)
    state = fifo_push(state, memory.detach(), capacity=2)
return x, state
```

伪代码展示单序列，实际 FIFO 保留元数据并支持逐样本有效标记。`step(y_t, mask_t, sens_t, state, frame_id, valid, sequence_id)` 返回复数 `[B,H,W]` 与新状态；`forward_sequence` 顺序调用 step，返回 `[B,T,H,W]`，不得把 T 合并进 batch 独立处理。

## 5. 数据与物理诊断

原始 H5 轴 `[B,Z,H,W,C]`，示例 `[1,15,448,256,4]`。`kData` 转为 `[B,T,C,H,W]`；`abs(image_sos[...,0])` 为幅度标签 `[B,T,H,W]`。单帧 mask `[B,1,H,W]`，线圈间广播。避免重复 batch 维及无指定维度 squeeze。

当前 Z 轴切片仅为代理序列，不代表真实动态 MRI 时间帧。按序列顺序处理，训练可打乱 volume，不能打乱内部帧。沿用现有 8:1:1 划分清单；已知患者 ID 时按患者分组，未知时明确 volume 级隔离的限制。

沿用本地 `gro.py` 的 CineVN GRO 实现，默认 R=8；保持原 seed/offset、训练 epoch 变化及验证测试固定掩码，不改变采样预算。所有出口掩码严格二值化为 `{0.0, 1.0}`（`(mask > 0)`），杜绝舍入碰撞累加值 `>1` 或整型回绕污染 `y` 与 `A^H A`；诊断同时报告实际加速率 `total_lines / sampled_lines`。灵敏度图仅来自当前已测 ACS 或推理可获得的独立校准数据，默认中心 16 线、平滑 sigma=2.0（复数实虚部分别高斯平滑），平滑后重新做 RSS 归一化（分母 `max(rss, eps*rss_max)`，零分母安全、尺度等变、信号像素 RSS=1）。不得使用 GT、全采样未测数据或未来帧作为模型输入。

训练前通过 check 入口检查：Full RSS 与 GT 的方向及尺度、Full SENSE（仅离线诊断）、zero-filled 与无学习 CG 基线、ACS 实际覆盖率、实际加速率、灵敏度归一化、FFT/SENSE 伴随误差及 CG 残差。全采样诊断与正式推理隔离。若 ACS 不完整应报告，不自动增加采样线。

## 6. 训练损失

令有效帧集合为 Ω，预测和 GT 同时除以该帧 GT 最大值（下限 epsilon），得到 p_t、g_t。GT 尺度仅用于监督与评价。

```math
\mathcal L_{L1}=\frac1{|\Omega|}\sum_{t\in\Omega}\mathrm{mean}|p_t-g_t|,\qquad
\mathcal L_{SSIM}=\frac1{|\Omega|}\sum_{t\in\Omega}(1-\mathrm{SSIM}(p_t,g_t)).
```

SSIM 使用可微 7×7 uniform window、data_range=1；与现有评价协议核对，小图像明确拒绝或采用一致的合法窗口。

```math
\mathcal L_{DC}=\frac1{|\Omega|}\sum_{t\in\Omega}\frac{\|A_tx_t^K-y_t\|_2^2}{\|y_t\|_2^2+\epsilon},\qquad
\boxed{\mathcal L=0.8\mathcal L_{L1}+0.2\mathcal L_{SSIM}+0.1\mathcal L_{DC}}.
```

训练与验证采用同一有效帧等权定义；DC 在原始物理尺度计算并参与梯度。`trainer.lambda_dc` 默认 0.1，可调整，设零仅关闭显式 DC Loss，不改变 CG 固定系数。另报告全局能量加权测量残差 `kspace_residual = sum(residual_energy)/(sum(measured_energy)+eps)`，不能与逐帧 DC Loss 混用。

## 7. 训练配置

唯一默认配置为 `configs/streaming_chm.yaml`。下表为配置语义，实际字段与现有解析器统一。

| 参数 | 默认值 |
|---|---|
| num_cascades | 10 |
| cg_iterations | 5 |
| CG lambda | 固定 0.1（非训练参数） |
| encoder_channels | [16,24,32,48] |
| input/output_channels | 1/1 |
| use_chm | true |
| history_length | 2 |
| patch_size / search_window / topk | 3 / 5 / 3 |
| gate_alpha_init | 0.01 |
| fft_norm | ortho |
| sampling_type / acceleration | gro / 8 |
| calib_lines / sens_smooth_sigma | 16 / 2.0 |
| epochs | 150 |
| optimizer | AdamW |
| lr / min_lr | 3e-4 / 1e-6 |
| weight_decay | 1e-4 |
| scheduler | 5% warmup + cosine |
| grad_clip | 1.0 |
| l1_weight / ssim_weight / lambda_dc | 0.8 / 0.2 / 0.1 |

每 volume 内逐帧 backward，按有效帧数平均梯度，每 volume 更新一次参数。Scheduler 按实际 optimizer update 推进。训练日志记录 LR、global_step、裁剪前梯度范数 `grad_norm_before_clip`、裁剪比例 `grad_clip_ratio`、`kspace_residual`、末级 CG 线性系统相对残差 `linear_system_relative_residual`（epoch 汇总为 `train_linear_system_relative_residual`）、`gate_mean`/`gate_std`（有有效历史门控生效的帧上统计，CHM 关闭或无门控帧为 null）、`alpha_mean`/`alpha_std` 与 `gate_alpha`、各损失和验证指标，并在验证阶段按统一计时口径记录 `avg_frame_inference_ms`（及 `val_avg_frame_inference_ms`/`val_first_frame_ms`/`val_steady_frame_ms`）。保存 `best_psnr.pt`、`best_ssim.pt`、`last.pt`，含模型、optimizer、scheduler、epoch、global_step、随机状态、配置及最佳指标；支持新版 checkpoint resume。旧 checkpoint 不兼容时明确报错，不实现旧模型兼容分支。

## 8. 训练与推理入口

保留现有五个入口，以下命令沿用原 README 的接口，更新代码后须核对参数解析器。默认数据目录 `../data`，沿用现有划分；仅在明确需要重建清单时使用 prepare 的 `--force`。

```bash
python prepare_streaming_chm.py --config configs/streaming_chm.yaml
python check_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --device cuda --set model.use_chm=false --output-dir runs/no_chm
python train_streaming_chm.py --config configs/streaming_chm.yaml --resume runs/streaming_chm/checkpoints/last.pt --device cuda
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --output runs/streaming_chm/test_metrics.json
python infer_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --save-preds runs/streaming_chm/infer_preds --output runs/streaming_chm/infer_metrics.json
```

## 9. 评价指标与验收

报告幅度 L1、PSNR、SSIM、NRMSE、k-space residual、参数量、峰值显存、首帧延迟、稳态延迟及平均单帧推理时间 `avg_frame_inference_ms`。保持现有 PSNR/SSIM 定义，不通过更改评价协议提高指标。

**计时口径：** eval + inference_mode，模型与输入已在目标设备；预热后重置 FIFO，再计时每个有效帧完整 step（包括 SENSE/CG、全部 Cascade、历史读取和写入），不含 H5 I/O、mask/sens 预处理、指标计算及预测保存。CUDA 使用 events 或同步后的 perf_counter；CPU 使用 perf_counter。batch=1，平均值为所有有效帧耗时总和除以有效帧数，包含每个序列首帧；另报告首帧和后续帧均值。记录设备、精度、输入尺寸、帧数及预热设置。预热帧不计入统计，不能污染正式状态。

| 测试 | 验收标准 |
|---|---|
| 数据与网络 | 单通道输入输出；不同 H/W 正确恢复；3×3 patch padding 无边缘丢失 |
| SENSE | 伴随内积相对误差 <1e-5；仅正交 FFT |
| CG | 全采样单位灵敏度解析解一致；固定 0.1、最多 5 步；混合零残差无 NaN，梯度有限 |
| CHM | 局部 Top-3、边界 mask、同位置时间路由、全无效旁路；各级参数独立 |
| FIFO | 最终重建特征、每帧写入一次、detach、跨序列/样本隔离 |
| 因果性 | 从原始输入预处理开始扰动未来帧，当前及更早输出不变 |
| 接口 | step 与 forward_sequence 一致 |
| 训练 | 三帧以上端到端梯度有限；L1/SSIM/DC 定义一致；scheduler 与 resume 正确 |
| 推理 | 有效帧计时准确，JSON 输出全部指标 |

## 10. 实验设计

优先比较 zero-filled、无学习 CG、同架构无 CHM、完整 CHM。进一步消融历史长度、局部对齐、时间路由、门控和 DC 权重；错误过去历史仅用于诊断，禁止读取未来。所有对照保持划分、GRO 掩码、评价协议和训练预算一致。仅保留有实际研究用途的消融开关，不为复现旧版维护旧网络、旧 FHR、旧历史缓存或旧训练分支。

当前已知旧实验指标为 PSNR 27.217 dB、SSIM 0.7718，仅作问题背景；新版尚未训练验证，不承诺性能提升。

## 11. 参考文献

- [Learning Truncated Causal History Model for Video Restoration, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/309fd617a4168d592e543690fbd094db-Paper-Conference.pdf)
- [TURTLE 官方实现](https://github.com/Ascend-Research/Turtle)
- [CineVN 官方实现](https://github.com/marcvornehm/CineVN)
