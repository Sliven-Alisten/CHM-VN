# CHM-VN：因果历史建模与物理数据一致性的 MRI 逐帧重建

基于 [CineVN](https://github.com/marcvornehm/CineVN) 的展开式重建框架与 [TURTLE](https://github.com/Ascend-Research/Turtle) 的因果历史建模思想，CHM-VN 利用已完成重建的历史帧辅助当前帧恢复。

## Concat-VN

`configs/concat_vn.yaml` 选择 `model.architecture=concat_vn`。原 CHM-VN 配置仍可使用，未指定 architecture 时默认选择 `chm_vn`。

Concat-VN 在每级 Cascade 的共享 Encoder 前拼接当前复数图像和历史最终重建图像。默认 `history_length: 2`，输入通道依次为当前帧实部、虚部、上一帧实部、虚部、上两帧实部、虚部。Encoder 输入通道数为 `2 * (1 + history_length)`，Decoder 输出两通道复数残差。独立 Decoder、跳跃连接和 CG 数据一致性沿用原结构。网络不实例化 CHM。

历史 FIFO 按样本维护，仅在当前帧全部 Cascade 和最终 CG 完成后写入一次。缓存保存已 detach 的原尺度复数图像，各级拼接时均使用当前测量的 RMS 尺度归一化。缺失历史填零，sequence_id 改变时清空对应样本缓存。新序列也可传入 `state=None`。训练、验证及推理均按时间顺序调用逐帧重建，历史输入不使用 GT。

训练、评价和推理使用现有入口

```bash
python train_streaming_chm.py --config configs/concat_vn.yaml --device cuda
python evaluate_streaming_chm.py --config configs/concat_vn.yaml --checkpoint runs/concat_vn/checkpoints/best_psnr.pt --split test --device cuda --output runs/concat_vn/test_metrics.json
python infer_streaming_chm.py --config configs/concat_vn.yaml --checkpoint runs/concat_vn/checkpoints/best_psnr.pt --split test --device cuda --save-preds runs/concat_vn/infer_preds --output runs/concat_vn/infer_metrics.json
```

可通过 `--set model.history_length=3` 调整历史长度。评价和推理从 checkpoint 恢复模型配置，须使用与训练一致的权重结构。现有 `--history-mode bypass_chm` 在 Concat-VN 中表示将历史输入置零，`wrong_history` 使用更早的已完成帧。CUDA Graph 路径也保存最终复数图像并在每帧结束后更新 FIFO。

## 推理可视化

`infer_streaming_chm.py` 默认在 `--save-preds` 目录中为每个 volume 保存 `<volume_id>_overview.png`。每列对应一帧，四行依次为 Ground truth、Zero-filled、Reconstruction 和相对绝对误差。Zero-filled 与 Reconstruction 行标注逐帧 PSNR、SSIM 的平均值。误差为幅度差除以该帧 GT 最大值，色标固定为 0–0.25。标题包含模型、训练轮数、Cascade/CG 数量、checkpoint 和 volume 名称。超过 20 帧时按顺序分页保存。

可用 `--visualization-dir <目录>` 指定图片目录，或用 `--no-visualizations` 关闭图片输出。原有预测 `.pt` 和指标 JSON 继续保存。绘图需要安装 `requirements.txt` 中的 Matplotlib。

## 项目结构与环境

代码按用途放置，入口脚本留在仓库根目录，模型实现集中在 `src/streaming_chm/`：

```text
configs/                 默认配置与消融实验配置
src/streaming_chm/       模型、CHM、CG/SENSE、数据、训练、评价实现
tests/                   单元测试
splits/                  数据划分清单与准备报告
exp02_150ep/             历史实验记录
prepare_*.py             数据准备与检查入口
train_*.py               训练入口
evaluate_*.py            评价入口
infer_*.py               推理入口
```

`runs/`、数据目录和 Python 缓存已加入 `.gitignore`，运行结果应写入 `runs/`，避免新日志和 checkpoint 混进源码提交。当前依赖安装方式：

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements.txt` 固定 PyTorch 2.0.x，并配置 CUDA 11.8 wheel 索引；CPU 环境可按 PyTorch 官方安装命令替换对应 wheel。

当前版本已完成：双通道复数 U-Net（`complex_ri`）、动态空间 U-Net 层级（默认 `[16,32,64]`、2 次下采样）、余弦相似度 + 自适应阈值 + 显式匹配置信度的瓶颈 CHM、阈值/置信度预热、按 Cascade 启用 CHM、DC Loss 权重 1.0、可选 Gradient Loss、完整训练统计与 HFEN/Gradient MAE/NMSE 评价、三种历史诊断模式、按 Query Patch 分块、可选 AMP，以及默认启用的 CUDA Graph 整帧训练/前向推理加速与后台数据预取。旧单通道幅度模式与 `[16,24,32,48]`（3 次下采样）结构保留用于消融复现。本次未启动任何新的 150 epoch 完整训练；既有 `exp02_150ep` 与数据划分未改动，历史未跟踪的 `exp03_no_chm_150ep` 记录未纳入本次提交。

## 1. 整体架构

默认配置（`configs/streaming_chm.yaml`，对应 B4 + DC=1.0）：

```text
当前测量 y_t → SENSE adjoint → x_t^0 = A_t^H y_t
    ↓ 每个 Cascade（共 10 级）
复数归一化（实部/虚部共享 scale） → Shared Encoder → Bottleneck CHM ← History FIFO
                                                        ↓
                                   独立 Decoder + 当前帧 skip features
                                                        ↓
                         双通道实/虚部残差 → z = x + delta_complex * scale
                                                        ↓
                             复数 CG Data Consistency（固定 λ=0.1，5 步）
                                                        ↓
                                                  x_t^{k+1}
    ↓ 最后一级完成
最终重建 x_t^K → Shared Encoder（同表示归一化）→ detach → FIFO 写入一次
```

- 默认 10 个 Cascade，每级 CG 固定 5 步，CG 正则化系数固定为 `0.1`（不是训练参数，也不随 `lambda_dc` 改变）。
- 共享 Encoder，每个 Cascade 独立 Decoder 与独立 CHM（仅启用的 Cascade 有 CHM 参数）。
- 默认拓扑：`complex_ri`，`encoder_channels=[16,32,64]`，`num_pool_layers=2`，`input_channels=2`，`output_channels=2`。
- 默认 CHM：`cosine` + `adaptive_threshold`（阈值 0.60、相对 margin 0.10、最多 4 个候选）+ 显式匹配置信度（`confidence_temperature=0.10`）+ 阈值预热。
- 默认损失：`0.8*L1 + 0.2*(1-SSIM) + 1.0*DC_Loss + 0.0*Gradient_Loss`。

## 2. 图像表示与数学定义

### 2.1 共享测量尺度

对当前帧测量计算 SENSE 伴随 $A_t^Hy_t$，按样本只在 H、W 维求 RMS 尺度，停止梯度并设置下限：

$$
s_t=\max\left(\sqrt{\mathrm{mean}_{H,W}\left|A_t^Hy_t\right|^2},\,10^{-6}\right).
$$

实部与虚部（或幅度）共享同一个 $s_t$。

### 2.2 `complex_ri` 模式（默认）

输入为 `complex64` 的 $x_t^k\in\mathbb{C}^{B\times H\times W}$。网络输入：

$$
x^{\mathrm{norm}}=\frac{x_t^k}{s_t},\qquad
\mathrm{input}=\mathrm{stack}\left[\Re(x^{\mathrm{norm}}),\,\Im(x^{\mathrm{norm}})\right]\in\mathbb{R}^{B\times2\times H\times W}.
$$

U-Net 输出双通道 $\delta_t^k\in\mathbb{R}^{B\times2\times H\times W}$，分别表示归一化实部残差与虚部残差：

$$
\Delta_t^k=\delta_{t,0}^k+i\delta_{t,1}^k,\qquad
z_t^k=x_t^k+s_t\Delta_t^k.
$$

`complex_ri` 模式不做幅度非负截断、不强制恢复原始相位、不预测单通道幅度残差；U-Net 使用普通实值 `Conv2d` 处理两个通道。SENSE、FFT/IFFT、CG 和 k-space 数据一致性始终在原始物理尺度上进行。AMP 环境下双通道复数转换与 CG 固定使用 `float32/complex64`。

### 2.3 `magnitude` 模式（公平消融保留）

$$
m_t^k=|x_t^k|,\qquad
\mathrm{input}=\frac{m_t^k}{s_t}\in\mathbb{R}^{B\times1\times H\times W},
$$

$$
z_t^k=\max(m_t^k+s_t\delta_t^k,0)\cdot\frac{x_t^k}{|x_t^k|+\epsilon}.
$$

### 2.4 FIFO 编码一致性

每帧最后一级 CG 完成后，使用**同一**表示与归一化方式编码最终重建结果，只写入一次 FIFO 并 detach：

$$
B_t=\mathrm{detach}\left(E_{\mathrm{bottleneck}}\left(\mathrm{enc}(x_t^K/s_t)\right)\right),
$$

其中 `enc` 在 `complex_ri` 下为 `stack([Re, Im])`，在 `magnitude` 下为 `|x|/s`。当前帧编码与历史帧编码完全一致。

### 2.5 物理数据一致性

$$
A_t(x)=M_t\odot\mathcal F(S_t\odot x),\qquad
A_t^H(y)=\sum_c\overline{S_{t,c}}\odot\mathcal F^{-1}(M_t\odot y_c).
$$

每级求解：

$$
\min_u \frac12\|A_tu-y_t\|_2^2+\frac{0.1}{2}\|u-z_t^k\|_2^2
\iff (A_t^HA_t+0.1I)u=A_t^Hy_t+0.1z_t^k,
$$

以 $z_t^k$ 为初值最多执行 5 步复数 CG（已收敛样本保持当前迭代），使用 complex64、逐样本实部 Hermitian 内积及有限值/正曲率检查，保留当前帧计算图。FFT/IFFT 仅作用于 H、W，使用中心化正交归一化。

## 3. 动态空间 U-Net 结构

网络由 `encoder_channels` 与 `num_pool_layers` 动态构造，只有一套网络代码。要求 `len(encoder_channels) == num_pool_layers + 1`。每个层级使用 `3×3 Conv2d`、Residual Conv Block、`AvgPool2d(2,2)` 下采样、nearest interpolation 上采样、Encoder-Decoder skip 融合，输出层为 1×1 线性卷积。

默认 `encoder_channels=[16,32,64]`、`num_pool_layers=2`、`image_representation=complex_ri`（2 通道），448×256 示例尺寸：

| 层级 | 张量尺寸（省略 batch） |
|---|---|
| Input | 2×448×256 |
| Encoder0 (stem) | 16×448×256 |
| Down1 (AvgPool2d + block) | 32×224×128 |
| Down2 (AvgPool2d + block) | 64×112×64 |
| Bottleneck (2 个 Residual Conv Block) | 64×112×64 |
| Adaptive CHM | 64×112×64 |
| Decoder1 (nearest ↑ + conv + skip fuse) | 32×224×128 |
| Decoder0 (nearest ↑ + conv + skip fuse) | 16×448×256 |
| Output (1×1 linear) | 2×448×256 |

- 奇数 H/W：网络瓶颈为向下取整分辨率，解码器每级显式插值到实际 encoder skip 的尺寸，最后输出恢复精确输入 H/W。
- `normalization` 支持 `groupnorm`（默认）与 `instancenorm`；`activation` 支持 `silu`（默认）与 `leakyrelu`（斜率 0.01）。
- 保留原 `[16,24,32,48]`、`num_pool_layers=3` 作为可复现实验配置（通过同一动态构造器实现）。
- 不引入非因果时间卷积，不访问未来帧。

## 4. Adaptive CHM

### 4.1 局部候选与相似度

当前特征与各历史帧特征投影为 Q/K/V，并划分为不重叠的 `patch_size×patch_size` patch；Bottleneck 高宽向上补齐到 `patch_size` 倍数（padding mask 保留部分有效边缘 patch），每个 Query 在对应位置周围 `search_window×search_window` 网格内检索，只 gather 局部候选，不构造全局 N×N 矩阵。

有效候选要求：在窗口内、与 Query 的交集非空、不越界、历史帧有效。余弦相似度只在 Q/K 共同有效像素上计算：

$$
\mathrm{dot}=\sum_{c,p\in\mathrm{both}} Q_{n,p,c}K_{q,p,c},\quad
\|Q\|=\sqrt{\sum_{c,p\in\mathrm{both}}Q^2},\quad
\|K\|=\sqrt{\sum_{c,p\in\mathrm{both}}K^2},
$$

$$
\mathrm{sim}(Q,K)=\mathrm{clamp}\left(\frac{\mathrm{dot}}{\|Q\|\,\|K\|+\epsilon},-1,1\right).
$$

范数过小（`<=1e-8`）、全部 padding、越界候选与无效历史帧均被屏蔽。`similarity_type` 还支持原 `scaled_dot_product`：

$$
\mathrm{sim}=\frac{\sum Q\odot K\odot\mathrm{both}}{\sqrt{C\cdot|\mathrm{both}|}}.
$$

### 4.2 自适应候选选择

对每个 batch、历史帧、Query Patch 独立计算。先取有效局部候选最高相似度 $s_{\max}$，保留同时满足：

$$
s_c\ge\tau_{\mathrm{thr}}\quad\text{且}\quad s_c\ge s_{\max}-\Delta_{\mathrm{margin}}
$$

的候选，再按相似度保留最多 `max_candidates=4` 个。有效候选数允许为 0、1、2、3、4；不强制至少保留一个，也不用无效候选补足。`fixed_topk` 模式复现原 Top-3 逻辑（`topk=3`，softmax 对相似度不做 temperature 缩放；有效候选不足时用实际数量）。

### 4.3 候选聚合

$$
w_c=\mathrm{masked\_softmax}_{c\in\mathcal C}\left(\frac{s_c}{T}\right),\qquad
\widehat V_{i,n}=\frac{\sum_c w_c\,\mathrm{valid}_{c}\,V_{i,c}}
{\sum_c w_c\,\mathrm{valid}_{c}}.
$$

- 仅在有效候选上归一化；所有候选无效时 `weights=0`、聚合特征为 0，不产生 NaN/Inf。
- 只有一个有效候选时权重严格为 1。
- 保留像素级有效贡献归一化，避免边界 padding 稀释；输出裁剪回原 Bottleneck 尺寸，不裁剪原始 MRI 边缘。
- 全局/局部计算分块可配置：`patch_chunk_size`（默认 1024；设 `null` 关闭分块）。分块仅在 Query Patch 维切分，已验证分块前后输出与梯度一致；数值敏感的余弦归一化与 masked softmax 内部固定 float32。

### 4.4 Temporal Router

Temporal Router 只在同一 Query 位置的历史帧之间计算，并将空间匹配成功 mask 传入：

$$
a_{i,n}=\mathrm{masked\_softmax}_{i}\left(
\frac{q_n^\top k_{i,n}}{\sqrt{C\cdot|\mathrm{both}|}}+b_i
\right),\qquad
G_n=\sum_i a_{i,n}v_{i,n}.
$$

无有效空间匹配或整帧无效的历史帧不能参与时间 Softmax；若某 Query 所有历史帧均无匹配，则该位置历史增量严格为零。Router 不再执行任何全局空间注意力。

### 4.5 显式匹配置信度与门控

对每个历史帧/Query Patch：

$$
\mathrm{conf}_{i,n}=
\begin{cases}
\sigma\left(\dfrac{s_{\max}-\tau_{\mathrm{thr}}}{T_{\mathrm{conf}}}\right), & \text{存在有效选中候选},\\
0, & \text{无有效候选}.
\end{cases}
$$

通过 Temporal Router 权重聚合得到综合匹配置信度：

$$
C_n=\sum_i a_{i,n}\,\mathrm{conf}_{i,n},
$$

再按与 patch padding 完全一致的裁剪还原规则还原为 Bottleneck 空间尺寸 `[B,1,H_b,W_b]`。门控与最终输出：

$$
g=\sigma\left(\mathrm{Conv}_{1\times1}\left(
\mathrm{SiLU}\left(\mathrm{Conv}_{1\times1}([F,U,|F-U|])\right)\right)\right),
\qquad U=W_OG,
$$

$$
\boxed{F_{\mathrm{out}}=F+\alpha_k\cdot C\cdot g\odot U}.
$$

- `alpha_k` 为每个生效 Cascade 独立可学习参数，初始化为 0.01。
- 置信度只乘一次；不重复乘两次 confidence。
- 所有历史无效或无可靠候选时，即使输出投影含 bias，也通过逐像素条件严格保证 $F_{\mathrm{out}}=F$。
- `use_match_confidence=false` 时置信度退化为“该位置是否存在选中候选”的可用性 mask（再经 Router 权重聚合），用于独立验证显式置信度的效果。

### 4.6 相似度阈值预热

配置：`threshold_warmup_enabled: true`、`threshold_warmup_start_ratio: 0.05`、`threshold_warmup_end_ratio: 0.20`、`threshold_warmup_start_threshold: 0.0`。

训练进度 $p=\mathrm{global\_step}/\mathrm{total\_updates}$：

- $p\le0.05$：使用 cosine `fixed_topk`（原 Top-3 逻辑），关闭绝对阈值、相对 margin 与显式置信度抑制（`confidence_blend=0`，置信度退化为可用性）。
- $0.05<p<0.20$：阈值从 `threshold_warmup_start_threshold`（默认 0.0）线性升到目标阈值 0.60，同时置信度混合系数从 0 线性升到 1，逐步启用阈值与置信度机制。
- $p\ge0.20$：使用目标阈值 0.60 与完整显式置信度。
- 起始阈值默认 0.0 由余弦相似度范围 $[-1,1]$ 与随机/初期 Q/K 分数集中分布在 0 附近设计，可通过 `threshold_warmup_start_threshold` 覆盖为基于训练集统计的合理值；阈值从不使用测试集确定。
- `global_step` 保存在 checkpoint 中，resume 后预热进度按同一公式恢复；`model.step(return_diagnostics=True)` 仍返回 `effective_similarity_threshold` 与 `chm_stage` 等诊断字段（fixed_topk 阶段阈值为 `null`，ramp/target 为数值），默认训练日志不再输出这些字段。
- 训练中的验证与正式推理均明确采用**固定目标阈值策略**（不启用 warmup，不依赖进度）。
- 仅当 `threshold_warmup_enabled` 且 `selection_mode=adaptive_threshold` 时启用预热；固定 Top-3 配置本身不启用预热。

### 4.7 指定 Cascade 使用 CHM

`chm_cascade_indices: null` 表示全部 Cascade 使用 CHM；例如 `[0,1,2,3,4,5,6]` 表示前 7 级启用 CHM，后 3 级直接使用当前帧 Bottleneck 特征（不构建对应 CHM 参数）。所有生效 CHM 读取同一份历史快照；每帧最终 CG 完成后只写入一次 FIFO；`model.use_chm=false` 时完全关闭历史计算、CHM 参数与 FIFO 写入。

### 4.8 显存与性能

- 新 Bottleneck 为 1/4 分辨率（默认 64 通道），空间 patch 数约为旧 1/8 分辨率的 4 倍。CHM 仅做局部窗口搜索与向量化 gather/topk/masked softmax，支持按 Query Patch 分块（默认 1024），避免全局注意力矩阵与不必要特征复制。
- 训练默认关闭诊断（`trainer.debug_logging=false`）：eager 路径以 `return_diagnostics=False` 调用 `model.step`，CUDA Graph 路径跳过诊断统计计算与累积，避免额外的 GPU 同步；开启 `trainer.debug_logging=true` 时才计算并写入 `debug_metrics.jsonl`；训练日志不保存完整 attention matrix。
- 可选训练 AMP：`trainer.amp=true`（默认 false），U-Net 使用 autocast，CHM 数值计算、复数转换与 CG 保持 float32/complex64。
- 进一步性能优化（默认启用）：`trainer.compile=true` 时对满足尺寸阈值的 CUDA 训练形状（`H*W >= 65536`，按帧数选取最多 3 个常见 `(C,H,W)`，总像素预算 `3*448*256`）使用 **CUDA Graph 捕获整帧训练步骤**（单帧 B=1 的 SENSE、10 Cascade 的 Encoder/CHM/Decoder/CG、历史特征编码、损失与反向传播一并捕获；每帧一次前向回放 + 一次反向回放，历史 FIFO 在反向入队后更新，数值检查 `check=False` 不做主机同步）。阶段由固定 Top-K 切换到自适应阈值时释放旧图并按新选择模式重新捕获；形状过小、AMP、`grad_diag_interval>0`、`compile=false` 或捕获失败时自动回退原 eager 路径。验证/评价/推理（`_validate`、`evaluate_streaming_chm.py`、`infer_streaming_chm.py`，含 `bypass_chm` / `wrong_history`）捕获仅前向的 CUDA Graph，逐帧输出与 eager 完全一致。此外：训练/验证数据加载使用后台线程预取 HDF5 与 GRO 掩码并 pinned 异步拷贝；偶数 H/W 的 SENSE 使用相位折叠等价中心化 FFT 路径；CG 使用实/虚交错视图并对数学校验提供 `check=False` 延迟检查；SSIM 7×7 均匀核按 dtype/device 缓存且不再在捕获期间构造主机张量；`estimate_sens_from_kspace` 仅在 `verbose=True` 时统计 ACS 覆盖率；默认 `patch_chunk_size=1024`。可通过 `--set trainer.compile=false` 关闭 CUDA Graph 加速或减小 `patch_chunk_size` 以适配小显存。

## 5. 历史 FIFO 与接口

```python
# 示意接口（实际沿用项目既有签名）
A, AH = build_sense_operators(mask_t, sens_t)  # 项目内通过 sense_forward/sense_adjoint 实现
ahy = AH(y_t)
scale = ahy.abs().square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-6).detach()
x = ahy
for k in range(num_cascades):
    inp = stack([(x/scale).real, (x/scale).imag], dim=1)  # magnitude 模式为 |x|/scale
    feat, skips = shared_encoder(inp)
    if use_chm and k in active_chm_cascades and history_exists:
        feat = chm[k](feat, history_slots, schedule=...)
    delta = decoders[k](feat, skips)
    z = x + complex(delta[:, 0], delta[:, 1]) * scale  # magnitude 模式做非负+相位保持
    x = complex_cg(lambda v: AH(A(v)) + 0.1*v, ahy + 0.1*z, x0=z, steps=5)
if use_chm and valid:
    with torch.no_grad():
        final_inp = stack([(x/scale).real, (x/scale).imag], dim=1)
        memory = shared_encoder.encode_bottleneck(final_inp)
    state = fifo_push(state, memory.detach(), capacity=2)
return x, state
```

`step(y_t, mask_t, sens_t, state, frame_id, valid, sequence_id, return_diagnostics=False, warmup_progress=None, bypass_chm=False, history_lag=0)` 返回复数 `[B,H,W]` 与新状态；`forward_sequence` 顺序调用 `step`，返回 `[B,T,H,W]`，不把 T 合并进 batch。FIFO 仅保留成功重建的有效帧（最终 CG 特征的 detach 副本），各 batch 样本独立，切换 `sequence_id` 清空对应样本历史，无效帧不入队，严格因果。

## 6. 损失函数

令有效帧集合为 $\Omega$，预测与 GT 均除以该帧 GT 最大值（下限 epsilon）得到 $p_t,g_t$；GT 尺度仅用于监督与评价。

$$
\mathcal L_{L1}=\frac1{|\Omega|}\sum_{t\in\Omega}\mathrm{mean}|p_t-g_t|
$$
$$
\mathcal L_{SSIM}=\frac1{|\Omega|}\sum_{t\in\Omega}(1-\mathrm{SSIM}(p_t,g_t))
$$
$$
\mathcal L_{DC}=\frac1{|\Omega|}\sum_{t\in\Omega}\frac{\|A_tx_t^K-y_t\|_2^2}{\|y_t\|_2^2+\epsilon}
$$
$$
\mathcal L_{grad}=\frac1{|\Omega|}\sum_{t\in\Omega}\left[
\mathrm{mean}|D_xp_t-D_xg_t|+\mathrm{mean}|D_y p_t-D_y g_t|\right]
$$

$$
\boxed{\mathcal L=0.8\mathcal L_{L1}+0.2\mathcal L_{SSIM}+\lambda_{dc}\mathcal L_{DC}+\lambda_{grad}\mathcal L_{grad}}.
$$

- 默认 `trainer.l1_weight=0.8`、`ssim_weight=0.2`、`lambda_dc=1.0`、`lambda_grad=0.0`；推荐 Gradient Loss 实验使用 `lambda_grad=0.05`。
- DC Loss 保持原有定义，在原始物理尺度计算且保留梯度；只调整训练损失中的 `trainer.lambda_dc`，CG 内部固定正则化系数仍为 0.1。
- SSIM 使用可微 7×7 uniform window、data_range=1；小图像明确拒绝。
- `L1`、`SSIM`、`PSNR` 计算定义与评价协议保持不变；GT 始终是幅度标签，L1/SSIM 在 `abs(pred_complex)` 与 GT 之间计算，不构造不存在的复数 GT。
- `kspace_residual = sum_valid ||A_t x_t - y_t||^2 / (sum_valid ||y_t||^2 + eps)` 为全局能量加权诊断，与逐帧 DC Loss 分开报告。

## 7. 配置参数

唯一默认配置为 `configs/streaming_chm.yaml`（与 `MODEL_DEFAULTS`/`TRAINER_DEFAULTS` 完全一致）。下表为新/变更参数语义（其余数据与训练字段沿用现有解析器）：

| 参数 | 默认值 |
|---|---|
| num_cascades / cg_iterations | 10 / 5 |
| CG lambda | 固定 0.1（非训练参数） |
| image_representation | `complex_ri`（可选 `magnitude`） |
| encoder_channels / num_pool_layers | `[16, 32, 64]` / 2 |
| input_channels / output_channels | 2 / 2（`complex_ri`）；`magnitude` 必须 1/1 |
| normalization / activation | `groupnorm` / `silu`（可选 `instancenorm` / `leakyrelu`） |
| chm_cascade_indices | `null`（全部） |
| history_length / patch_size / search_window | 2 / 3 / 5 |
| topk / max_candidates | 3 / 4 |
| similarity_type | `cosine`（可选 `scaled_dot_product`） |
| selection_mode | `adaptive_threshold`（可选 `fixed_topk`） |
| similarity_threshold / relative_margin | 0.60 / 0.10 |
| temperature / confidence_temperature | 0.10 / 0.10 |
| use_match_confidence | `true` |
| gate_alpha_init | 0.01 |
| threshold_warmup_enabled | `true` |
| threshold_warmup_start_ratio / end_ratio | 0.05 / 0.20 |
| threshold_warmup_start_threshold | 0.0 |
| patch_chunk_size | 1024（`null` 关闭分块） |
| use_local_align / use_temporal_router / use_gate | `true` / `true` / `true` |
| fft_norm | `ortho` |
| l1_weight / ssim_weight | 0.8 / 0.2 |
| lambda_dc / lambda_grad | 1.0 / 0.0 |
| epochs / optimizer / lr / min_lr / weight_decay | 150 / AdamW / 3e-4 / 1e-6 / 1e-4 |
| warmup_fraction / scheduler / grad_clip | 0.05 / cosine / 1.0 |
| amp / compile / grad_diag_interval | `false` / `true` / 0（0 关闭低频共享梯度诊断；`compile` 启用整帧训练/推理 CUDA Graph 加速，小尺寸/AMP/`grad_diag_interval>0` 自动回退 eager） |
| debug_logging | `false`（默认仅输出精简 epoch 日志；设为 `true` 时额外写入 `debug_metrics.jsonl`） |
| seed / device / output_dir | 42 / cuda / `runs/streaming_chm` |
| data.root / split_manifest / acceleration | `../data` / `splits/split_manifest.json` / 8 |
| calib_lines / sens_smooth_sigma / sens_eps | 16 / 2.0 / 1e-6 |

默认使用 ACS-GRO 欠采样：每帧在相位编码方向固定采集中心 `acs_lines=16` 条 ACS，再从 ACS 外 GRO 候选中均衡选取其余线。总预算严格为 `round(W / acceleration)`，默认 W=256、R=8 时每帧恰为 32 条，ACS=16 条、外围 GRO=16 条；掩码是 `{0,1}`。`calib_lines` 控制敏感性图使用的中心校准窗口，默认 16，且它不大于 `acs_lines`。准备、训练预取、检查、评估和推理均读取同一配置。

ACS-GRO 只用当前帧实际观测到的 k-space 估计敏感性图，不会从完整 k-space 补入未采样数据。检查命令会分别报告实际总加速率、每帧采样线数、ACS 覆盖率和外围采样线数。若当前检出中数据位于仓库内 `./data`，运行命令时追加 `--data-root data` 即可。

## 8. 训练日志、评价指标与诊断

### 8.1 训练日志与调试日志

默认每个 epoch 在终端输出三行，并向 `metrics.jsonl` 写入一条合法 JSON（JSONL 保留原始数值精度，仅终端做小数位格式化）：

```text
Epoch [002/150] | LR: 8.00e-05 | Time: 146.06s
Train | Loss: 0.114613 | L1: 0.050294 | SSIM-L: 0.367814 | DC: 0.008151
Val   | Loss: 0.099813 | PSNR: 21.682 | SSIM: 0.6803 | NRMSE: 0.4655 | KRes: 4.856e-03
```

- 默认 epoch 字段：`epoch`、`lr`、`train_l1_loss`、`train_ssim_loss`、`train_dc_loss`、`train_total_loss`、`val_total_loss`、`val_psnr`、`val_ssim`、`val_nrmse`、`val_kspace_residual`、`epoch_seconds`。PSNR 保留 3 位小数、SSIM/NRMSE 保留 4 位小数、Loss 保留 6 位小数，LR 与 k-space residual 使用科学计数法。
- 固定的数据划分、模型、优化器、scheduler 与损失配置只在训练开始时输出一次；产生新的最佳 PSNR/SSIM checkpoint 时额外输出一条 `[best]` 提示。`global_step`、`best_psnr`、`best_ssim`、optimizer/scheduler 状态与 `rng_state` 仍完整保存于 checkpoint（`metrics` 字段为该 epoch 的精简记录）。
- 旧版 `metrics.jsonl` 的 `type`、`global_step`、`lr_next`、`train_frames`、`train_volumes`、`train_kspace_residual`、梯度统计、`gate_alpha`、`scheduler`、`best_psnr`、`best_ssim`、`val_mag_l1*`、`val_l1_loss`、`val_ssim_loss`、`val_dc_loss` 及逐 volume/逐 Cascade 明细不再默认输出；`log_every`/`log_volumes` 配置键已移除（旧配置/旧 checkpoint 中的这两个键在校验时被忽略，以保证 resume 兼容）。
- `trainer.debug_logging`（默认 `false`）：开启后额外写入独立文件 `debug_metrics.jsonl`，每 epoch 一条，字段为 `epoch`、`global_step`、`train_grad_norm_mean`、`train_grad_norm_max`、`train_grad_clip_scale_mean`、`gate_alpha`、`gate_mean`（无 CHM 时为 `null`，`gate_alpha` 为 `[]`）、`lr_next`；当 `trainer.grad_diag_interval > 0` 时额外写入 `shared_grad_norm_image`、`shared_grad_norm_dc`。`train_grad_clip_scale_mean` 是梯度裁剪缩放系数的 epoch 均值（未触发裁剪时为 1.0），不是触发裁剪的步数比例。
- 调试信息不会混入终端默认输出或 `metrics.jsonl`；关闭 `debug_logging` 时跳过仅用于调试的额外统计计算与 GPU 同步（如读取逐 Cascade `alpha`、`return_diagnostics`、CUDA Graph 诊断累积）。
- 可选低频共享编码器梯度诊断：`trainer.grad_diag_interval > 0` 且 `trainer.debug_logging=true` 时，每隔 N 个 optimizer step 在带历史帧上分别计算图像损失项与 DC Loss 在共享 `encoder.*` 参数上的梯度范数（默认 0 关闭）。

### 8.2 评价指标

保留 `mag_l1`、`PSNR`、`SSIM`、`NRMSE`、`kspace_residual`、参数量、峰值显存、首帧延迟、稳态延迟、平均单帧推理时间；新增：

- **NMSE**：$\mathrm{NMSE}=\sum(p-g)^2/(\sum g^2+\epsilon)$；现有 `nrmse` 保留为 $\sqrt{\mathrm{NMSE}}$。
- **Gradient MAE**：物理幅度单位下的 `0.5*(mean|dx(pred)-dx(gt)| + mean|dy(pred)-dy(gt)|)`。
- **HFEN**：统一 LoG 滤波器：`kernel_size=15`、`sigma=1.5`、`normalization='zero_mean_l1'`（核零均值、L1 归一化）、zero padding；按每帧 GT 最大值归一化后计算 `||LoG(pred)-LoG(gt)||_2 / (||LoG(gt)||_2 + eps)`。滤波器参数记录在评价 JSON 的 `metric_definitions.hfen_log_filter` 中。

评价 JSON 新增 `metrics_first_frame`（每个序列首帧）、`metrics_with_history`（实际可用历史帧）、`metrics_no_history`（无可用历史帧）分组汇总，并记录 `history_mode` / `offline_diagnostic`；每 volume 记录 `history_frames`。计时口径与旧版一致：eval + inference_mode、预热后重置 FIFO、CUDA 使用 events、CPU 使用 perf_counter，计时完整 `model.step`（含 SENSE/CG/全部 Cascade/CHM/FIFO），不含 I/O、mask/sens 预处理、指标计算与保存。测试阶段终端默认仅输出整个测试集的一行汇总：`[summary] mag_l1=... psnr=... ssim=... nrmse=... kspace_residual=... avg_frame_inference_ms=... first_frame_latency_ms=... steady_state_latency_ms=... peak_memory_mb=... num_parameters=...`，不再逐 volume 打印 `[eval]` 行或完整 JSON；`--output` 文件仍保留完整汇总、分组指标与 `per_volume` 明细。

### 8.3 推理诊断模式

`evaluate_streaming_chm.py` / `infer_streaming_chm.py` 新增 `--history-mode`：

1. `normal`（默认）：正式因果 FIFO 历史；官方评价。
2. `bypass_chm`：同一 checkpoint 强制旁路所有 CHM 注入与历史写入（保留相同权重与 Encoder/Decoder）。
3. `wrong_history`：离线负对照，使用“过期的过去历史”（跳过最新 1 个已完成帧，使用严格更早的过去帧）；只在独立 FIFO 状态运行，不使用未来帧，不污染正式评价状态（`offline_diagnostic=true`，建议使用独立 `--output` 文件）。

## 9. 入口、消融配置与运行命令

保留原有五个入口（`prepare_streaming_chm.py`、`check_streaming_chm.py`、`train_streaming_chm.py`、`evaluate_streaming_chm.py`、`infer_streaming_chm.py`）。

```bash
# 默认新配置：准备/检查/训练/续训/评价/推理
python prepare_streaming_chm.py --config configs/streaming_chm.yaml
python check_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --config configs/streaming_chm.yaml --resume runs/streaming_chm/checkpoints/last.pt --device cuda
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --output runs/streaming_chm/test_metrics.json
python infer_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --save-preds runs/streaming_chm/infer_preds --output runs/streaming_chm/infer_metrics.json
# 可选：AMP 训练 / 低频共享梯度诊断
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda --set trainer.amp=true
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda --set trainer.grad_diag_interval=50
# 历史诊断模式（同一 checkpoint，输出到独立文件）
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --history-mode bypass_chm --output runs/streaming_chm/diag_bypass.json
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --history-mode wrong_history --output runs/streaming_chm/diag_wrong_history.json
```

### 9.1 消融实验 YAML

`configs/ablation/` 下为 12 个可直接运行的完整 YAML（输出目录均在 `runs/ablation/` 下各自独立，不覆盖 `exp02_150ep`/`exp03_no_chm_150ep`）；所有配置共享相同数据划分、GRO 采样器/掩码种子、训练预算（150 epoch、AdamW、lr 3e-4、weight_decay 1e-4、grad_clip 1.0、l1=0.8、ssim=0.2、seed=42）和评价协议：

| 实验 | 配置 | 说明 |
|---|---|---|
| A0 | `A0_magnitude_legacy_unet_no_chm_dc0.1.yaml` | magnitude + 原 [16,24,32,48] U-Net + no CHM + DC=0.1 |
| A1 | `A1_magnitude_legacy_unet_top3_chm_dc0.1.yaml` | magnitude + 原 U-Net + 原 Top-3 CHM（scaled dot, fixed_topk, 无显式置信度）+ DC=0.1 |
| A2 | `A2_complex_legacy_unet_no_chm_dc0.1.yaml` | complex_ri + 原 U-Net + no CHM + DC=0.1 |
| A3 | `A3_complex_new_unet_no_chm_dc0.1.yaml` | complex_ri + [16,32,64] + no CHM + DC=0.1 |
| A4 | `A4_complex_new_unet_top3_chm_dc0.1.yaml` | complex_ri + [16,32,64] + 原 Top-3 CHM + DC=0.1 |
| B2 | `B2_complex_new_unet_cosine_top3_dc0.1.yaml` | complex_ri + [16,32,64] + Cosine Top3 + DC=0.1 |
| B3 | `B3_complex_new_unet_adaptive_no_conf_dc0.1.yaml` | complex_ri + [16,32,64] + Adaptive Threshold（`use_match_confidence=false`）+ DC=0.1 |
| B4 | `B4_complex_new_unet_adaptive_conf_dc0.1.yaml` | complex_ri + [16,32,64] + Adaptive Threshold + Match Confidence + DC=0.1 |
| B5 | `B5_b4_first7_chm_dc0.1.yaml` | B4 仅前 7 个 Cascade 使用 CHM（`chm_cascade_indices=[0..6]`） |
| C1 | `C1_b4_dc0.5.yaml` | B4 + DC=0.5 |
| C2 | `C2_b4_dc1.0.yaml` | B4 + DC=1.0（默认配置的 DC 部分） |
| C3 | `C3_b4_dc1.0_grad0.05.yaml` | B4 + DC=1.0 + Gradient Loss=0.05 |

```bash
# 每组消融的完整运行命令（逐组执行；如数据在 ./data 追加 --data-root data）
python train_streaming_chm.py --config configs/ablation/A0_magnitude_legacy_unet_no_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/A1_magnitude_legacy_unet_top3_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/A2_complex_legacy_unet_no_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/A3_complex_new_unet_no_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/A4_complex_new_unet_top3_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/B2_complex_new_unet_cosine_top3_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/B3_complex_new_unet_adaptive_no_conf_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/B4_complex_new_unet_adaptive_conf_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/B5_b4_first7_chm_dc0.1.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/C1_b4_dc0.5.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/C2_b4_dc1.0.yaml --device cuda
python train_streaming_chm.py --config configs/ablation/C3_b4_dc1.0_grad0.05.yaml --device cuda

# 统一评价协议示例（每个实验目录分别评价）
python evaluate_streaming_chm.py --checkpoint runs/ablation/B4_complex_new_unet_adaptive_conf_dc0.1/checkpoints/best_psnr.pt --split test --device cuda --output runs/ablation/B4_complex_new_unet_adaptive_conf_dc0.1/test_metrics.json
```

也可通过 `--set` 覆盖任意配置，例如：

```bash
python train_streaming_chm.py --device cuda --set model.use_chm=false --set model.image_representation=magnitude --set model.input_channels=1 --set model.output_channels=1 --set model.encoder_channels=[16,24,32,48] --set model.num_pool_layers=3 --output-dir runs/quick_ablation
```

## 10. Checkpoint 兼容性与历史实验核对

### 10.1 新旧 checkpoint

- 当前 checkpoint 格式升级为 `streaming_chm_v3`，保存 `model`、`optimizer`、`scheduler`、`epoch`、`global_step`、`config`、`best_metrics`、`rng_state`、`metrics`；resume 校验 model 配置完全一致并严格加载 `state_dict`，支持恢复 epoch/global_step/LR 调度与阈值预热进度（由 `global_step/total_updates` 计算）。
- 旧 `streaming_chm_v2` checkpoint（单通道旧 U-Net 状态字典、旧默认配置）与本版本网络结构/参数键不兼容，`load_checkpoint` 会明确抛出 `Incompatible checkpoint` 错误（包含 legacy/v2 提示），不保留旧模型兼容分支。因此 `exp02_150ep/checkpoints/*` 与 `exp03_no_chm_150ep/checkpoints/*` 仅作为历史结果保留，不能用于本版本 resume 或直接评测；需用新配置重新训练生成 v3 checkpoint。

### 10.2 既有实验与旧 README 的不一致项（以实际源码/日志为准）

检查 `exp02_150ep` 与 `exp03_no_chm_150ep` 后确认：

- **exp02_150ep**：旧配置 schema（`patch_size=8`、`topk=5`、`cg_iterations=3`、`lr=0.001`、`weight_decay=0`、`normalize_for_loss=true`、`chm_heads=4`、`share_encoder/use_state_align/use_fhr/lambda_eps/lambda_init/chm_position` 等），当前 `config.py` 已明确拒绝这些旧键；训练日志包含可学习的逐 Cascade `lambda_k`（末轮升到约 0.36–10.12，并非固定 CG 0.1），没有 `gate/alpha`、`SSIM/DC Loss` 等当前日志字段。其最佳 val PSNR 为 **26.3416 dB（epoch 148）**、最佳 val SSIM 为 **0.7626（epoch 134）**，末轮为 26.1932 dB / 0.7609（`val_kspace_residual≈0.1024`）；旧 README 所写“27.217 dB / 0.7718”无法由现有 `exp02_150ep/metrics.jsonl` 复现。
- **采样修复与加速率**：当前代码在数据出口对 GRO 掩码严格二值化 `(mask>0)`，测试与 `check_streaming_chm.py` 报告 `actual_R(total/sampled)=8.0000`（与 nominal R=8 一致）；`exp02` 日志早于该修复/诊断字段，未记录实际加速率，不能据其日志核验实际加速率。`exp03` 使用当前采样器/二值掩码协议。
- **exp03_no_chm_150ep**：工作区历史中曾存在的未跟踪训练目录（未纳入本次提交），旧格式、`use_chm=false`、`data.root=data`；日志记录到 epoch 93/150（并非完成 150 轮），最佳 val PSNR **28.9032 dB（epoch 92）**、最佳 val SSIM **0.7939（epoch 90）**，末轮 28.8771 dB / 0.7924；因无 CHM，其 `gate_mean/gate_std/alpha_mean/alpha_std` 为 null、`gate_alpha=[]`。
- 旧 README 称“正式全量训练尚未运行”，但工作区历史记录中存在上述 `exp02`（150 epoch）与 `exp03`（93 epoch）记录；旧入口 docstring 示例写 `best.pt`，实际保存的是 `best_psnr.pt`、`best_ssim.pt`、`last.pt`。本 README 已按实际源码与日志更新。
- 旧实现在 `configs/streaming_chm.yaml` 的默认单通道幅度配置可由消融 A1（及 A0/A2 等）复现其核心设置；`exp02_150ep/` 与数据划分未被本次修改触碰，未跟踪的 `exp03_no_chm_150ep/` 未纳入本次提交。

## 11. 单元测试、冒烟测试与实测结果

运行：

```bash
python -m unittest discover -s tests -v
```

测试按职责拆在 `test_config.py`、`test_model.py`、`test_history.py`、`test_operators.py`、`test_training.py` 和 `test_requirements.py`，共享夹具集中在 `tests/_support.py`。共 **48 个测试**，覆盖复数双通道互转/零残差恒等、magnitude 与 complex_ri 前向、2/3 次下采样与奇数尺寸、当前帧与 FIFO 编码一致性、余弦相似度公式、动态候选数 0/1/2/3/4、全低阈值严格恒等（即便输出投影含 bias）、单有效历史帧 Router、局部无匹配不影响其他位置、边界 padding/零范数、全无效 masked softmax 无 NaN、置信度/Gate 有限梯度、分块与非分块数值与梯度一致、FIFO 每帧一次写入/detach/样本与序列隔离/因果性、CG 固定 0.1、lambda_dc=1.0 与 Gradient Loss 梯度、三帧端到端反向、部分 Cascade CHM、预热 schedule 与 checkpoint resume、fixed_topk 回归、SENSE 伴随与二值 Mask 回归、HFEN/Gradient MAE/NMSE、三种历史诊断模式与首帧/有历史分组指标、全部消融 YAML 加载与一致性检查等。GitHub Actions 在 Python 3.10 与 3.11 的 CPU 环境运行该测试集。

- **CPU 合成小尺寸冒烟**（`CUDA_VISIBLE_DEVICES=""`，16×16、3 帧、2 Cascade、1 CG step，complex_ri 与 magnitude 各一次前向+反向）：两次输出均为 `(1,3,16,16)`，输出与全部参数梯度有限，耗时约 0.31s；CPU 诊断路径返回 21 个字段且有限。
- **CUDA 真实尺寸测试**（448×256、4 线圈、15 帧测试 volume，未训练随机权重仅用于显存/性能/管线验证，不代表重建质量）：
  - 默认 B4/C2（1,426,300 参数）：`avg_frame_inference_ms≈126.6`（首帧≈64.4ms，稳态≈131.1ms），评价峰值显存≈366.06 MB；仅模型 step 基准峰值约 225 MB。
  - CUDA Graph 整帧训练实测（448×256、batch=1、含损失+反向，10 Cascade 默认 B4/C2）：eager 单帧约 **335 ms/帧**（不同运行 334–380 ms，CPU 下发 2 万余个小 kernel 导致 GPU 利用率仅约 20–25%）；启用 `trainer.compile=true` 的整帧 CUDA Graph 捕获后约 **83 ms/帧**（约 4× 加速），训练阶段 GPU 利用率基本保持 100%。完整数据集 1 epoch 实测（124 训练 volume、1796 帧、15 验证 volume，含固定 Top-K→自适应阈值阶段切换的图释放/重捕获与验证推理图捕获）：`epoch_seconds=169.06 s`（此前同配置旧实现日志约 545–550 s/epoch，约 3.2× 加速）；nvidia-smi 1 s 采样 173 个点，平均 GPU 利用率 **92.5%**，中位数 100%，146/173 个采样点为 100%（其余主要来自进程启动、图捕获、验证/数据准备间隙）。数值上，图内前向损失与 eager 逐帧一致（loss maxdiff=0.0），参数梯度差异在 cuDNN/TF32 自身重复运行随机误差量级内（单帧约 1e-5，eager 重复运行本身约 6e-6）；已实测默认配置、magnitude + legacy U-Net（A1）与无 CHM（A3）的图捕获，以及真实尺寸下的图内断点续训（resume 到 epoch 2）。
  - 验证/评价/推理前向 CUDA Graph 实测（默认 10 Cascade、448×256）：验证单帧 `avg_frame_inference_ms` 由 eager 约 **99.98 ms** 降至 **29.58 ms**，全部验证指标/损失与 eager 完全一致（maxdiff=0.0）；`evaluate_streaming_chm.py` 的 `normal` / `bypass_chm` / `wrong_history` 三种模式在真实数据上保存的预测幅度与 eager 均逐元素一致（maxdiff=0.0），3 Cascade 快速测试中单帧约 24.6→9.0 ms（另已核对三种模式输出互不相同）。显存方面：单个整帧训练图捕获时 `max_memory_allocated≈4.7 GB`、预留约 4.8 GB；同阶段两个形状/两个阶段图约 9.6 GB 预留，切换阶段释放旧图后自动回收（9.58→4.90 GB）；全部在 24 GB RTX 4090 上验证通过。
  - 数据准备加速：后台线程预取 HDF5 读取（约 0.38 s/volume）+ ACS-GRO 掩码生成 + pinned 异步拷贝，与 GPU 训练重叠；`estimate_sens_from_kspace` 静默路径不再计算并拷贝 ACS 覆盖率统计；SSIM 均匀核缓存消除捕获期间主机张量创建。
  - 同架构无 CHM A3（969,300 参数）：`avg_frame_inference_ms≈61.6`（首帧≈65.2ms，稳态≈61.3ms），评价峰值显存≈359.03 MB。
  - 单帧训练前向+反向实测峰值显存（448×256、batch=1、chunk=512）：约 **4.32 GB**；chunk=128/512/null 的 autograd 峰值接近（分块主要降低前向临时峰值并保持梯度一致）。
  - 参数量（构造实测）：A0=1,128,298；A1=1,386,578；A2=1,128,628；A3=969,300；A4=1,426,300；B4=1,426,300；B5=1,289,200；C2=1,426,300。旧 exp03 记录的无 CHM 参数量为 686,954（旧架构）、评价记录平均 58.0ms/峰值 705.5MB（历史产物，测量实现与本次不完全相同，仅作背景对照；新默认 B4 增加参数与 CHM 计算，显存/耗时变化以本节实测为准，未运行完整 150 epoch 训练，不虚构重建指标）。
- 本机未安装 `scipy/skimage`，HFEN 使用自实现的统一 LoG conv 核（参数已记录）；无新增外部依赖。
- **实测与估算区分**：上表中的参数量为逐配置构造精确计数（实测）；推理耗时/显存实测覆盖默认 B4/C2（含评价指标计算）与 A3（无 CHM）；单帧训练峰值显存实测覆盖默认 B4/C2（448×256、batch=1、chunk=512）。其余未运行配置（A0/A1/A2/A4/B2/B3/B5/C1/C3 等）的显存仅可按参数量、生效 CHM 级数与 1/4 分辨率 Bottleneck 激活规模估算，未逐一实测；不对未运行实验虚构重建指标或耗时。

## 12. 推荐实验运行顺序

1. 先运行 A0/A3/A2/A4 验证基础表示、U-Net 深度/通道与旧 Top-3 CHM 的影响（尤其确认新 U-Net 与 complex_ri 是否改善结构/高频细节）。
2. 运行 B2 对照 cosine 相似度与固定 Top-3；再运行 B3（自适应阈值无显式置信度）与 B4（自适应阈值 + 显式置信度），分别隔离动态候选选择与匹配置信度的贡献。
3. 运行 B5 检验只在前 7 级注入 CHM 是否减少后期过平滑/提升高频保持。
4. 运行 C1→C2→C3 扫描 DC Loss 权重（0.5/1.0）与 Gradient Loss（0.05），观察 PSNR/SSIM/HFEN/Gradient MAE 与 `zero_match_ratio`、`similarity_mean`、`match_confidence_mean`、`history_injection_ratio` 等训练统计；每组使用同一份训练预算/种子/数据划分与统一评价协议，使用 `normal` 历史模式做正式评价，并按需用 `bypass_chm`、`wrong_history` 做离线诊断对照。

## 13. 参考文献

- [Learning Truncated Causal History Model for Video Restoration, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/309fd617a4168d592e543690fbd094db-Paper-Conference.pdf)
- [TURTLE 官方实现](https://github.com/Ascend-Research/Turtle)
- [CineVN 官方实现](https://github.com/marcvornehm/CineVN)
