# CineVN + CHM：基于因果历史建模与物理数据一致性的 MRI 逐帧重建

本文档说明如何在 [CineVN](https://github.com/marcvornehm/CineVN) 工程中新增可配置的 `streaming_chm` 模型。模型在 CineVN 的 MRI 重建流程上引入轻量化因果历史建模模块（Causal History Model, CHM），并在每个 Cascade 中结合基于共轭梯度法（CG）的物理数据一致性更新。模型按照序列顺序逐帧处理，每次只使用当前帧和已经完成重建的历史帧，不读取任何未来帧。

**单帧 U-Net 约定**　每一帧独立进入 U-Net，输入和输出通道数均为 1，张量分别为 `[B,1,H,W]`。输入是当前复数图像估计的幅度图，输出是单通道幅度修正量。时间维不拼接到通道维，也不把前后帧堆叠为 U-Net 输入。U-Net 只处理当前帧；历史信息仅在每个 Cascade 的 Bottleneck 处通过一个 CHM 模块引入。编码器、解码器的其他位置均不进行历史特征融合。

**轻量化 CHM 约定**　每个 Cascade 仅在 Bottleneck 处放置一个 CHM。State Align Block 不在整幅历史特征图上做全局检索，而是对当前 patch 只搜索历史帧中以相同空间位置为中心的 `5×5` 局部 patch 邻域，并从有效候选中选取 Top-k（默认 `k=5`）进行加权融合。不同 Cascade 内的 CHM 参数完全独立，不共享 Q/K/V 投影、匹配缩放参数或历史路由参数。

**历史队列约定**　历史长度为 `L` 的 FIFO 队列按帧维护。一个队列项保存某一已完成帧在各 Cascade Bottleneck 处的特征；当前帧的第 `k` 个 Cascade 只读取历史帧第 `k` 个 Cascade 对应的 Bottleneck 特征。当前帧全部 Cascade 完成并得到最终输出后，才将当前帧各 Cascade 的 Bottleneck 特征作为一个队列项写入 FIFO；队列超过 `L` 时移除最旧帧。

**数据范围说明**　当前示例数据形状为 `[1,15,448,256,4]`，其中 `15` 若代表 Z 轴切片数，则它只是当前工程中用于验证有序历史传播的序列轴，并不等同于真实动态 MRI 的时间帧。模型结构按因果视频序列设计；若要验证真实动态 MRI 的时间重建能力，训练和测试必须使用具有真实时间维度的数据，并按时间顺序处理。不能仅凭 Z 轴切片实验声称已经验证了动态时间保真度。

---

## 1. 模型目标与整体思路

常规逐帧 MRI 重建主要依赖当前帧的欠采样 k-space 数据。对于连续视频帧或动态 MRI，相邻帧之间通常存在结构和运动连续性。若每一帧完全独立重建，模型无法利用已经恢复的历史帧来补充当前帧欠采样导致的缺失信息。为此，`streaming_chm` 在 CineVN 的级联重建框架中引入轻量化 CHM：只在每个 Cascade 的 Bottleneck 处执行一次局部历史检索与融合，避免在多个 U-Net 解码尺度重复执行注意力计算。

模型采用展开级联结构。每个 Cascade 由两个连续步骤组成：

1. **历史条件重建（History-conditioned Reconstruction）**：将当前帧的单通道幅度估计输入 U-Net。编码器只提取当前帧特征；在 Bottleneck 处，当前特征通过该 Cascade 独立的 CHM 读取历史 FIFO 队列中同一 Cascade 的 Bottleneck 特征。解码器不再读取历史信息，最终输出单通道幅度修正量。
2. **物理数据一致性（Data Consistency）**：将幅度修正量与当前复数图像估计的相位结合，得到复数参考图像，再通过 CG 求解带有 k-space 测量约束的优化问题，得到当前 Cascade 的复数输出。

整体流程如下：

```text
当前帧复数估计 x_t^k
        │
        ├── 取幅度 |x_t^k|，形成单通道输入 [B,1,H,W]
        ▼
Historyless U-Net Encoder（只处理当前帧）
        │
        ▼
Bottleneck 特征 F_t^k
        │
        ├── CHM_k（仅此处调用；该 Cascade 独立参数）
        │      ├── 当前 patch
        │      └── 历史帧对应位置周围 5×5 patch 候选
        │             └── Top-k（默认 5）局部匹配与融合
        ▼
U-Net Decoder（不再使用历史特征）
        │
        ▼
单通道幅度修正量 Δm_t^k
        │
        ▼
幅度修正 + 当前相位保持，得到 z_t^k
        │
        ▼
CG 数据一致性求解
        │
        ▼
x_t^{k+1}（当前 Cascade 复数输出）
        │
        └── 作为下一 Cascade 输入

当前帧所有 Cascade 完成后：
将各 Cascade 的 Bottleneck 特征整体写入长度为 L 的 FIFO 历史队列
```

当前帧的历史队列在该帧所有 Cascade 中保持不变，只在当前帧全部重建完成后更新一次。队列中的每个帧记录包含各 Cascade 对应的 Bottleneck 特征；不保存全采样标签或未来帧信息。

## 2. 数学定义：历史增强与数据一致性

### 2.1 符号约定

| 符号 | 含义 |
|---|---|
| $`t`$ | 序列中的当前帧索引，按时间/序列顺序递增 |
| $`k`$ | Cascade 阶段索引，`k = 0, ..., K-1` |
| $`x_t^k`$ | 第 `k` 个 Cascade 开始时当前帧的复数图像估计 |
| $`m_t^k=\lvert x_t^k\rvert`$ | 当前复数估计的幅度图，作为 U-Net 的单通道输入 |
| $`F_t^k`$ | 当前帧在第 `k` 个 Cascade 的 Bottleneck 特征，经过 CHM 前提取 |
| $`H_t^k`$ | 历史 FIFO 队列中各已完成帧在第 `k` 个 Cascade 的 Bottleneck 特征集合 |
| $`\mathrm{CHM}_k`$ | 第 `k` 个 Cascade 独立的 CHM 模块，参数不与其他 Cascade 共享 |
| $`\widetilde F_t^k`$ | 当前 Bottleneck 特征经 $`\mathrm{CHM}_k`$ 融合历史信息后的特征 |
| $`\Delta m_t^k`$ | U-Net 解码器预测的单通道幅度修正量 |
| $`z_t^k`$ | 将幅度修正结果与当前相位结合后得到的复数参考图像 |
| $`A_t`$ | 当前帧的多线圈 SENSE 欠采样傅里叶测量算子 |
| $`y_t`$ | 当前帧实际观测到的多线圈欠采样 k-space 数据 |
| $`\lambda_k`$ | 第 `k` 个 Cascade 的数据一致性权重，要求严格大于 0 |
| $`u`$ | 数据一致性子问题中的临时复数优化变量 |

这里的 $`H_t^k`$ 只包含过去 `L` 帧在第 `k` 个 Cascade Bottleneck 处的特征，不包含当前帧或未来帧特征。算子中的 $`A_t^H`$ 表示线性算子的 Hermitian adjoint（共轭转置）。U-Net 的图像输入和输出通道均固定为 1；卷积网络内部的 Bottleneck 特征仍具有多个通道，CHM 在这些中间特征上工作。

### 2.2 第一步：单通道历史条件重建

第 `k` 个 Cascade 开始时，先从当前复数估计得到幅度图：

```math
m_t^k=|x_t^k|, \qquad m_t^k\in\mathbb{R}^{B\times1\times H\times W}.
```

U-Net 编码器只接收当前帧的 $`m_t^k`$，不接收历史帧，也不接收未来帧。编码器在 Bottleneck 处生成当前特征：

```math
F_t^k=E_k(m_t^k).
```

历史信息只在当前 Cascade 的 Bottleneck 处通过独立的 `CHM_k` 引入：

```math
\widetilde F_t^k=\mathrm{CHM}_k(F_t^k,H_t^k).
```

其中 $`H_t^k`$ 来自 FIFO 队列中已完成帧的第 `k` 级 Bottleneck 特征。`CHM_k` 在整个序列的时间维度上复用同一组参数，但不同 Cascade 之间不共享参数，即 $`\theta_{\mathrm{CHM}_i}\neq\theta_{\mathrm{CHM}_j}`$（当 $`i\neq j`$）。U-Net 的其他编码层和解码层不读取历史队列。解码器接收融合后的 Bottleneck 特征及当前帧的 skip features，输出单通道幅度修正量：

```math
\Delta m_t^k=D_k(\widetilde F_t^k,\mathrm{Skip}_t^k),
\qquad \Delta m_t^k\in\mathbb{R}^{B\times1\times H\times W}.
```

将该修正量加到当前幅度估计上，并限制幅度非负：

```math
m_{z,t}^k=\max\left(m_t^k+\Delta m_t^k,0\right).
```

由于后续 SENSE/CG 数据一致性求解工作在复数域，而 U-Net 只预测单通道幅度修正，因此将修正后的幅度与当前复数估计的相位结合，构造复数参考图像：

```math
z_t^k=m_{z,t}^k\odot\frac{x_t^k}{|x_t^k|+\epsilon}.
```

这里的相位保持操作是本项目为兼顾单通道视频网络与复数 MRI 物理模型而采用的适配方式，不是 TURTLE 原论文 CHM 的组成部分。它使网络负责利用历史帧改善幅度结构，而 CG 继续在复数域中根据实际多线圈测量更新图像。若后续实验需要网络同时学习相位修正，应另行设计复数/双通道输出版本，不能与当前单通道模型混为一谈。

当前帧没有有效历史（例如每个序列的第一帧）或关闭 CHM 时，`CHM_k` 退化为恒等映射，令 $`\widetilde F_t^k=F_t^k`$，模型仍可根据当前帧特征预测幅度修正量。

### 2.3 第二步：物理数据一致性

为了让历史增强结果符合当前帧的实际采集数据，在每个 Cascade 中构造如下优化问题：

```math
\boxed{
 x_t^{k+1}\approx\underset{u}{\arg\min}\;
 \underbrace{\frac{1}{2}\|A_tu-y_t\|_2^2}_{\text{符合当前真实测量}}
 +
 \underbrace{\frac{\lambda_k}{2}\|u-z_t^k\|_2^2}_{\text{保留历史增强结果}}
}\tag{1}
```

式（1）包含两个目标。第一项衡量候选图像经过 MRI 前向测量模型后，与真实欠采样 k-space 数据之间的差异，约束重建结果符合当前帧的物理测量。第二项衡量候选图像与历史增强结果 $`z_t^k`$ 之间的差异，避免数据一致性更新完全丢弃 U-Net 和 CHM 提供的结构信息。$`\lambda_k`$ 用于调节两项约束之间的相对强度。

这里使用 `u` 作为待优化变量，是为了与网络输入 $`x_t^k`$ 和网络预测结果 $`z_t^k`$ 区分开。优化完成后，最优解（实际实现中为有限步 CG 的近似解）才被定义为下一阶段的输入 $`x_t^{k+1}`$。

对式（1）求导并令梯度为零，可得对应的正规方程：

```math
\boxed{
 (A_t^H A_t+\lambda_k I)u
 =A_t^H y_t+\lambda_k z_t^k
}\tag{2}
```

由于 $`\lambda_k > 0`$，在常规 SENSE 测量算子下，左侧系统矩阵为 Hermitian 正定算子，可以使用复数共轭梯度法（Complex-valued CG）求解。得到近似解后，令：

```math
 x_t^{k+1}=u_{\mathrm{CG}}.
```

下一 Cascade 将 $`x_t^{k+1}`$ 作为新的输入，再次执行历史信息增强和数据一致性求解。需要注意，式（1）是**网络内部每个 Cascade 的数据一致性优化目标**，不是训练过程中直接对网络参数求导的完整监督损失。训练损失将在第 7 节单独定义。

### 2.4 数据一致性权重的作用

每个 Cascade 使用独立的可学习参数 $`\rho_k`$，并通过 Softplus 保证权重为正：

```math
\lambda_k=\mathrm{softplus}(\rho_k)+\varepsilon.
```

$`\lambda_k`$ 较大时，第二项权重更高，CG 解会更接近历史增强结果 $`z_t^k`$；$`\lambda_k`$ 较小时，测量一致性项的相对影响更强。两项的实际平衡还与 k-space 数据尺度、FFT 归一化方式和灵敏度图归一化有关，因此必须先统一数据尺度，再确定 $`\lambda_k`$ 的初始化值。

首版可令 $`\lambda_{\mathrm{init}}=0.1`$、`ε=1e-4`，并按反 Softplus 方式初始化 $`\rho_k`$。该值是实验起点，不应被视为适用于所有数据集的固定最优参数。

---

## 3. MRI 前向模型与 CG 实现

### 3.1 多线圈 SENSE 测量算子

对于当前帧，设复数图像为 $`x_t`$，第 `c` 个接收线圈的灵敏度图为 $`S_{t,c}`$，二维中心化正交傅里叶变换为 `F`，欠采样掩膜为 $`M_t`$。定义：

```math
 A_t(x_t)=M_t\odot\mathcal F(S_t\odot x_t),
```

其中线圈维度上分别执行灵敏度调制和傅里叶变换，$`M_t`$ 在各线圈间共享。对应的伴随算子为：

```math
 A_t^H(y_t)=\sum_{c=1}^{C}\overline{S_{t,c}}\odot
 \mathcal F^{-1}(M_t\odot y_{t,c}).
```

因此，正规方程中的矩阵向量乘法可写为：

```math
 v\longmapsto A_t^H(A_t(v))+\lambda_k v.
```

实现时不显式构造矩阵 $`A_t^H A_t`$，而是通过 FFT、灵敏度图乘法和伴随算子完成矩阵向量乘法。FFT/IFFT 仅作用于单帧图像平面内的 `H、W` 两个维度，不沿时间/序列轴执行 FFT。

### 3.2 CG 求解流程

对每个 Cascade，先计算一次 $`A_t^H y_t`$，再求解：

```math
 (A_t^H A_t+\lambda_k I)u
 =A_t^H y_t+\lambda_k z_t^k.
```

推荐将 $`z_t^k`$ 作为 CG 初始值：

```math
 u^{(0)}=z_t^k.
```

在有限迭代次数下，这种初始化更符合该子问题的参考点定义。CG 输出的近似解作为 $`x_t^{k+1}`$。首版默认每个 Cascade 执行 `J=3` 次 CG 迭代。除第 7.3 节定义的最终输出归一化 k-space 残差（同时作为训练 DC Loss）外，还可以记录 CG 迭代内部的线性系统相对残差；二者应区分命名。

复数 CG 需要注意以下实现细节：

- 使用 `complex64` 进行物理算子和 CG 运算；U-Net 始终接收单通道幅度图并输出单通道幅度修正量，只有 SENSE/CG 模块处理复数图像。
- 复数内积使用 `real(sum(conj(a) * b))` 得到实数标量，按样本独立归约，不能将不同样本的内积混在一起。
- 除法前检查分母并添加数值保护；对已收敛样本停止更新，避免零残差导致 NaN。
- 检查活动样本的曲率是否为正、输入和中间结果是否有限。若出现非正曲率或非有限值，应报错或记录异常，不能静默继续。
- CG 迭代过程中不能对解向量执行 `detach()`，否则会切断当前切片内数据一致性模块的梯度。

---

## 4. 网络结构设计

### 4.1 总体架构

网络采用轻量化 U-Net 式编码器—解码器结构，并在**每个 Cascade 的 Bottleneck 处只放置一个 CHM**。CHM 不出现在浅层编码器、skip connection 或解码器的其他尺度。该设计保留 TURTLE 中“当前帧特征查询历史帧特征”的基本思想，但将全局 patch 检索改为局部 `5×5` 邻域搜索，并将历史融合限制在 Bottleneck，以控制额外计算量。

本项目在此基础上保留 CineVN 的展开重建思路，在每个 Cascade 后增加 CG 数据一致性更新。各模块的职责如下：

- **单通道 U-Net 编码器**：输入当前帧的单通道幅度图 `[B,1,H,W]`，只提取当前帧的空间特征，不访问历史队列。
- **Bottleneck CHM**：每个 Cascade 在 Bottleneck 处调用一次独立 CHM。当前 patch 只与每个历史帧相同网格位置周围 `5×5` 邻域内的候选 patch 计算相似度，选择 Top-k 匹配特征融合。不同 Cascade 的 CHM 参数不共享。
- **单通道幅度修正头**：解码器只接收当前 Cascade 经 CHM 增强的 Bottleneck 特征和当前帧 skip features，输出 1 通道幅度修正量 $`\Delta m_t^k`$。解码器其他位置不再融合历史特征。
- **CG 数据一致性模块**：在复数域求解 SENSE 正规方程，保证更新结果符合当前帧实际采集的 k-space 测量。

为兼顾轻量化和级联阶段表达能力，U-Net 的具体共享策略沿用工程配置：编码器可以在 Cascade 之间共享，解码更新头可以按阶段独立；但无论采用何种 U-Net 参数共享方式，`CHM_k` 必须按 Cascade 分别实例化，不能共享参数。每个 Cascade 读取 FIFO 中自己阶段对应的历史 Bottleneck 特征，避免将不同 Cascade 的特征混合到同一个匹配空间。

### 4.2 单通道 Historyless U-Net 编码器

U-Net 的每帧图像输入通道数固定为 1。这里的“单通道”指输入 MRI 幅度图是单通道灰度图，并不是说网络内部所有层的通道数都为 1。经过下采样后，特征通道逐层增加，供解码器和 CHM 使用。

以输入幅度图 `448×256` 为例，编码器结构如下（表格省略 batch 维，尺寸按 `C×H×W` 表示）：

| 层级 | 操作 | 输出尺寸 |
|---|---|---|
| Input | 当前帧幅度图 | `1×448×256` |
| Stem | 卷积 `1→16`，GroupNorm + SiLU，不下采样 | `16×448×256` |
| Down1 | 步幅 2 下采样，`16→24` | `24×224×128` |
| Down2 | 步幅 2 下采样，`24→32` | `32×112×64` |
| Backbone | 两个双卷积残差块（32 通道） | `32×112×64` |

卷积核默认 `3×3`、padding 为 1，激活函数使用 SiLU。可优先采用 GroupNorm，避免小 batch 训练时 BatchNorm 统计量不稳定。Stem 将单通道幅度图扩展到 16 个特征通道，同时保留全分辨率特征作为解码器的 skip feature；随后两次步幅 2 下采样将通道数依次扩展到 24 和 32，Bottleneck 与 CHM 的特征维度均为 32。编码器在每个时刻只接收 $`m_t^k`$，不将前后帧沿 channel 维拼接。各级编码特征和 skip feature 传给当前 Cascade 的解码器。

### 4.3 CHM：Bottleneck 局部历史对齐与融合

本项目参考 [Learning Truncated Causal History Model for Video Restoration（NeurIPS 2024）](https://papers.nips.cc/paper_files/paper/2024/file/309fd617a4168d592e543690fbd094db-Paper-Conference.pdf) 中的 CHM 思路，并结合 CineVN 的级联重建框架进行轻量化修改。CHM 仅在每个 Cascade 的 Bottleneck 位置执行一次，不再放置在 U-Net 的其他解码尺度。其核心由局部 State Align 和历史特征融合/路由组成；本项目不采用论文中对整幅历史特征图进行全局检索的方式，而是限制候选区域为对应位置周围的 `5×5` patch 邻域。

设第 `k` 个 Cascade 当前帧的 Bottleneck 特征为 $`F_t^k`$，历史 FIFO 中同一 Cascade 的特征为：

```math
H_t^k=\left\{F_{t-L}^k,F_{t-L+1}^k,\ldots,F_{t-1}^k\right\}.
```

**（1）Patch 划分与特征投影。**

使用独立的 `1×1` 卷积将当前 Bottleneck 特征和历史 Bottleneck 特征映射到 Query、Key、Value 特征空间。之后将特征图划分为不重叠的 `p×p` patch。`patch_size=p` 与 `search_window=5` 是两个不同参数：前者决定每个 patch 的空间尺寸，后者决定在历史 patch 网格中检索的局部候选范围。

```math
\begin{aligned}
Q_t^k&=\mathrm{Patch}(W_Q^k*F_t^k),\\
K_{t-i}^k&=\mathrm{Patch}(W_K^k*F_{t-i}^k),\\
V_{t-i}^k&=\mathrm{Patch}(W_V^k*F_{t-i}^k).
\end{aligned}
```

**（2）State Align Block：对应位置周围的局部 `5×5` 搜索。**

对于当前帧特征图中的一个 Query patch，其空间网格坐标记为 `(a,b)`。在每一个历史帧中，只取以 `(a,b)` 为中心、向上下左右各扩展两个 patch 的局部候选集合：

```math
\mathcal N_{5\times5}(a,b)=\left\{(a+\delta_a,b+\delta_b)\;\middle|\;\delta_a,\delta_b\in\{-2,-1,0,1,2\}\right\}.
```

因此，每个 Query patch 在每个历史帧中最多只与 25 个候选 patch 计算相似度，不会与整幅历史特征图的所有 patch 做全局注意力。对有效候选计算缩放点积相似度：

```math
s_{t,i,p,q}^k=\frac{\left\langle Q_{t,p}^k,K_{t-i,q}^k\right\rangle}{\sqrt d},\qquad q\in\mathcal N_{5\times5}(p),
```

其中 `p` 表示当前 Query patch，`q` 表示局部窗口中的历史候选 patch，`d` 为 Query/Key 的特征维度。先屏蔽越界位置及无效历史帧，再在当前历史帧的有效局部候选中选取相似度最高的 Top-k 项。默认 `k=5`；若边界处有效候选少于 5 个，则使用实际有效候选数。对选中的分数进行 Softmax 归一化，并加权融合其 Value patch：

```math
\mathcal T_{t,i,p}^k=
\mathrm{TopK}_{q\in\mathcal N_{5\times5}(p)}
\left(s_{t,i,p,q}^k\right).
```

```math
\alpha_{t,i,p,q}^k=
\frac{\exp(s_{t,i,p,q}^k)}
{\displaystyle\sum_{q'\in\mathcal T_{t,i,p}^k}\exp(s_{t,i,p,q'}^k)},
\qquad q\in\mathcal T_{t,i,p}^k.
```

```math
\widetilde V_{t,i,p}^k=
\sum_{q\in\mathcal T_{t,i,p}^k}
\alpha_{t,i,p,q}^k V_{t-i,q}^k.
```

每个历史帧独立完成局部匹配和 Top-k 融合，再将对齐后的 patch 按当前 Query patch 的位置还原为特征图 $`\widetilde F_{t,i}^k`$。这里的对齐是局部隐式匹配：允许匹配位置在当前 patch 周围移动，但搜索范围固定在 `5×5` 邻域内。

**（3）Frame History Router：历史信息融合。**

完成局部对齐后，得到最多 `L` 张历史对齐特征图。使用当前 Bottleneck 特征作为查询依据，对各历史对齐特征进行轻量化路由/注意力融合，得到历史聚合特征：

```math
G_t^k=\mathrm{Router}_k\left(F_t^k,
\widetilde F_{t,1}^k,\ldots,\widetilde F_{t,L}^k\right).
```

再通过残差映射将历史信息注入当前 Bottleneck：

```math
\widetilde F_t^k=F_t^k+W_O^k*G_t^k.
```

Router 只作用于 Bottleneck 处的历史特征，不会在 U-Net 解码的其他尺度再次执行。历史队列为空时，直接令 $`\widetilde F_t^k=F_t^k`$；对于无效历史帧和越界 patch，必须在 Softmax 前屏蔽，不能让无效候选参与 Top-k 或归一化。

**（4）Cascade 参数独立。**

每个 Cascade 单独创建一套 CHM 参数：

```math
\mathrm{CHM}_k=\left\{W_Q^k,W_K^k,W_V^k,W_O^k,\theta_{\mathrm{Router}}^k\right\}.
```

不同 Cascade 之间不共享以上参数；同一 Cascade 的 CHM 在不同时间帧之间复用自身参数。历史状态也按 Cascade 索引读取，只将第 `k` 个 Cascade 过去帧的 Bottleneck 特征交给 `CHM_k`。

**（5）首版参数设置。**

| 配置项 | 默认值 | 说明 |
|---|---:|---|
| `history_length` | 2 | FIFO 可直接读取的历史帧数 `L` |
| `patch_size` | 8 | Bottleneck 特征图中每个 patch 的边长 |
| `search_window` | 5 | 以当前 patch 对应位置为中心的局部候选窗口边长，即最多 25 个候选 patch |
| `topk` | 5 | 每个 Query patch 在每个历史帧局部候选中保留的匹配数 |
| `chm_position` | `bottleneck` | 每个 Cascade 仅在 Bottleneck 处调用一次 CHM |
| `share_chm_across_cascades` | false | 不同 Cascade 的 CHM 参数不共享 |

`patch_size=8`、`search_window=5`、`topk=5` 和 `history_length=2` 是本项目首版的轻量化配置，不应描述为 TURTLE 论文规定的固定参数。Bottleneck 高宽无法被 `patch_size` 整除时，应明确指定 padding/cropping 规则或报告配置错误；不能静默丢弃特征区域。

### 4.4 U-Net 解码器与单通道幅度修正

U-Net 的输入和输出通道数都为 1。以输入 `448×256` 为例，内部特征通道按 `16→24→32→24→16` 变化，最终输出头再压缩到 1 个通道。CHM 只插入 Bottleneck 一次；其余解码层只执行普通的上采样、skip feature 融合和卷积，不再读取历史队列。

| 层级 | 操作 | 输出尺寸 |
|---|---|---|
| Input | 当前帧幅度图 | `1×448×256` |
| Stem | Conv3x3 `1→16`，GroupNorm + SiLU，保存全分辨率 `skip_full` | `16×448×256` |
| Down1 | Conv3x3 步幅 2 下采样，`16→24`，GroupNorm + SiLU，保存 `skip_half` | `24×224×128` |
| Down2 + Backbone | Conv3x3 步幅 2 下采样，`24→32`，再接两个 32 通道双卷积残差块 | `32×112×64` |
| Bottleneck CHM | 当前 Bottleneck 与对应 Cascade 的历史特征做局部对齐与融合 | `32×112×64` |
| Up1 | 上采样到 `H/2`，卷积 `32→24`，拼接 `skip_half`（24 通道），卷积融合 `24+24→24` | `24×224×128` |
| Up2 | 上采样到 `H`，拼接 `skip_full`（16 通道），卷积融合 `24+16→16` | `16×448×256` |
| Head | `1×1 Conv, 16→1`，线性输出幅度修正量 | `1×448×256` |

卷积默认 `3×3`、padding 为 1，激活函数使用 SiLU。上采样时使用对应 skip feature 的实际尺寸进行对齐，`align_corners=False`。输出头得到单通道 $`\Delta m_t^k`$，它是幅度修正量，不是双通道实部/虚部输出。随后按照第 2.2 节的相位保持方式生成复数 $`z_t^k`$，再送入 CG。

为降低计算量，当前设计不在 Up1、Up2 或其他解码层插入 CHM，也不维护多尺度历史队列。若编码器在 Cascade 之间共享，其输出通道和空间尺寸必须保持一致；但 `CHM_k` 仍按 Cascade 独立实例化。

### 4.5 每帧的完整前向过程

对当前帧 `t`，初始复数图像可由 SENSE 伴随重建得到：

```math
x_t^0=A_t^H y_t.
```

随后执行 `K` 个 Cascade。每个 Cascade 的 Bottleneck 特征先保存到当前帧的临时列表中，CHM 只读取进入当前帧时已经存在的历史队列；当前帧内部的 Cascade 不提前更新 FIFO。伪代码如下：

```python
# y_t:      [B, C, H, W] complex
# sens_t:   [B, C, H, W] complex
# mask_t:   [B, 1, H, W]
# state:    FIFO of completed frames; each item stores K bottleneck features

A, AH = build_sense_operators(mask_t, sens_t)
ahy = AH(y_t)
x = ahy
current_frame_features = []

for k in range(num_cascades):
    # The U-Net receives only the current frame's one-channel magnitude.
    mag = abs(x).unsqueeze(1)                 # [B, 1, H, W]

    # Historyless encoder: no temporal stack and no future-frame input.
    bottleneck, skips = encoders[k](mag)
    current_frame_features.append(bottleneck)

    # CHM exists only at this Cascade's bottleneck.
    # It reads only the past bottleneck features belonging to Cascade k.
    history_k = [item.features[k] for item in state]
    bottleneck_fused = chm[k](bottleneck, history_k)

    # Decoder has no other CHM/history access; output is one channel.
    delta_mag = decoders[k](bottleneck_fused, skips)  # [B, 1, H, W]

    mag_z = (mag + delta_mag).clamp_min(0.0)
    z = mag_z[:, 0] * x / (abs(x) + eps)

    lam = softplus(rho[k]) + eps
    rhs = ahy + lam * z
    normal_op = lambda v: AH(A(v)) + lam * v
    x = complex_cg(normal_op, rhs, x0=z, steps=cg_iterations)

# Update exactly once after the final Cascade has produced this frame's output.
if valid:
    new_item = FrameHistory(
        frame_id=t,
        sequence_id=sequence_id,
        features=[feat.detach() for feat in current_frame_features],
    )
    new_state = fifo_push(state, new_item, capacity=history_length)
else:
    new_state = state  # padded/invalid frames never enter the FIFO
return x, new_state
```

这里的 `current_frame_features[k]` 是当前帧第 `k` 个 Cascade 在 CHM 之前提取的 Bottleneck 特征。每个 Cascade 的 CHM 使用历史队列中相同 Cascade 索引的特征，因此不同阶段不会混用特征空间。当前帧所有 Cascade 完成后，才把这 `K` 份 Bottleneck 特征打包成一个 FIFO 队列项。历史特征入队时执行 `detach`，避免跨帧保留计算图；当前帧内部的 U-Net、CHM 和 CG 仍正常参与反向传播。

## 5. 流式历史状态与因果性约束

### 5.1 FIFO 历史队列定义

默认历史长度为 `L=2`。本项目只在 Bottleneck 使用 CHM，因此不需要为多个解码尺度分别维护队列。采用一个按帧组织的 FIFO 队列，每个队列项包含该帧在所有 Cascade Bottleneck 处提取的特征：

```math
\begin{aligned}
\mathcal Q_t&=\left[\mathcal B_{t-L},\ldots,\mathcal B_{t-1}\right],\\
\mathcal B_{\tau}&=\left(F_{\tau}^{0},F_{\tau}^{1},\ldots,F_{\tau}^{K-1}\right).
\end{aligned}
```

当前帧第 `k` 个 Cascade 只读取队列中每个历史帧记录的第 `k` 个特征：

```math
H_t^k=\left\{F_{t-L}^k,\ldots,F_{t-1}^k\right\}.
```

例如 `L=2` 时，可用历史关系如下：

| 当前帧 | 当前各 Cascade 可读取的历史帧 |
|---|---|
| `t=0` | 无历史 |
| `t=1` | `0` |
| `t=2` | `0, 1` |
| `t=3` | `1, 2` |
| `t=4` | `2, 3` |

队列每个元素保存 `frame_id`、`sequence_id`、有效标记，以及长度为 `K` 的 Bottleneck 特征列表。不得把不同 Cascade 的特征索引混淆；第 `k` 个 CHM 不能读取其他 Cascade 的 Bottleneck 特征。

### 5.2 状态更新规则

1. 当前帧进入模型时，先读取 FIFO 的快照。当前帧所有 Cascade 都只能读取该快照中的历史帧，处理过程中不更新队列。
2. 第 `k` 个 Cascade 在 CHM 之前产生当前帧 Bottleneck 特征 $`F_t^k`$，暂存到当前帧临时列表。该特征与该 Cascade 的历史特征具有相同的阶段语义和张量尺寸。
3. 当前帧完成全部 `K` 个 Cascade 并得到最终复数输出后，将 $`\{F_t^0,\ldots,F_t^{K-1}\}`$ 打包为一个帧记录，整体写入 FIFO。
4. FIFO 容量固定为 `L`。入队后若长度超过 `L`，弹出最旧帧。即每输出一帧，队列更新一次，而不是每个 Cascade 更新一次。
5. 入队特征执行 `detach`，截断跨帧反向传播；当前帧内部所有 Cascade、CHM 和 CG 仍保留梯度。
6. 切换患者、视频或 volume 时清空 FIFO，不能将前一个序列的状态带入下一个序列。
7. 若为 batch 对齐补齐无效帧，补齐位置不能写入历史队列，也不能参与训练损失或残差统计。

不同 Cascade 的 CHM 参数不共享，但同一 Cascade 的 CHM 在时间维度上共享参数。历史长度 `L` 限制的是模型直接读取的历史帧数量。由于之前恢复的帧输入可能已经受到更早 Cascade 历史信息影响，较早信息仍可能间接传播；因此应将其描述为“截断直接历史”，而不是“网络完全不包含更早帧的信息”。

### 5.3 接口设计

建议训练与推理共用同一个逐帧 `step` 接口，由调用方显式维护 FIFO 状态：

```python
step(y_t, mask_t, sens_t, state, frame_id, valid, sequence_id)
    -> (x_t, new_state)
```

其中 $`x_t`$ 为复数重建图像 `[B,H,W]`。`state` 是容量为 `L` 的 FIFO；每个元素包含该帧在所有 Cascade 的 Bottleneck 特征。另提供序列接口：

```python
forward_sequence(y, mask, sens, sequence_id, valid_mask=None)
    -> x_pred  # [B,T,H,W] complex
```

`forward_sequence` 必须沿时间/序列轴递增调用 `step`，不能将 `T` 维直接合并进 batch 后独立重建，否则无法形成真实的因果状态传递。

## 6. 数据接口与预处理

### 6.1 当前示例数据

原始输入轴为 `[B,Z,K1,K2,C]`，依次表示 batch、Z 轴切片、两个平面内 k-space 维度和接收线圈。图像字段对应 `[B,Z,H,W,C]`。

| 字段 | 示例形状与类型 | 用途 |
|---|---|---|
| `kData` | `(1,15,448,256,4)`，`complex64` | 全采样多线圈 k-space，用于生成欠采样测量 |
| `image_coil` | `(1,15,448,256,4)`，`complex64` | 离线核验傅里叶变换、方向、尺度及线圈图像关系 |
| `image_sos` | `(1,15,448,256,1)`，`complex64` | 全采样幅度监督标签，取绝对值并去掉最后一个单通道维度 |
| `input.json`、`manifest.json`、`seqdict.json` | object | 检查采集信息、序列信息及数据组织方式 |

将 `kData` 转换为 `[B,Z,C,K1,K2]`：

```python
kspace = kData.permute(0, 1, 4, 2, 3)
target_mag = abs(image_sos[..., 0])  # [B, Z, H, W]
```

文件本身已经带有 batch 维。如果 Dataset 是按 volume 组织数据，应先按首轴索引对应 volume，避免 DataLoader 再添加一层 batch 维。单层测量 $`y_t`$ 和灵敏度图 `sens_t` 的形状为 `[B,C,448,256]`，掩膜为 `[B,1,448,256]`，并在同一切片的线圈间广播。不要使用不指定维度的 `squeeze()`，以免 batch 维或空间维在特定样本下被意外删除。

### 6.2 欠采样掩码：沿用 CineVN 的 GRO 模式

欠采样掩码不再自行设计随机 Cartesian 模式，统一使用 CineVN 项目中已有的 **GRO（Golden Ratio Offset）** 采样实现。CineVN 将 GRO 作为可选的变密度 Cartesian 采样模式，官方预处理入口通过 `--mask_types gro` 指定；加速率由 `--accelerations` 配置。具体以当前 checkout 中的采样函数和预处理配置为准，优先直接调用或复用原实现，不要另写一个外观相似但分布不同的 GRO 生成器。

当前帧的欠采样测量写为：

```math
y_t=M_t^{\mathrm{GRO}}\odot kData_t.
```

其中 $`M_t^{GRO}`$ 由 CineVN 的 GRO 采样实现生成，并按原项目定义沿序列变化；同一帧的掩码在接收线圈间共享。需要保存实际使用的 mask 或可复现的生成参数，包括加速率、随机种子/offset、中心校准线设置和帧索引映射。训练、验证和测试应遵循相同的 GRO 生成约定，避免不同实验使用了不一致的掩码分布。

CineVN 原项目的预处理示例包含 `--mask_types gro`，并通过 `--accelerations` 指定目标加速率。接入 `streaming_chm` 时应沿用仓库当前版本的实际接口；如果数据适配层需要调整张量维度，只做维度包装，不改变 GRO 采样规则。掩码广播后形状为 `[B,1,H,W]`，并作用于所有线圈的 k-space。Z/时间序列轴不参与二维 FFT；每一帧仅在平面内两个 k-space 维度执行 FFT。

---

### 6.3 FFT 与算子一致性

内部统一使用中心化、正交归一化的二维 FFT/IFFT，并在实现前核对原始数据是否已经执行 `fftshift`、`ifftshift`，确认数据方向和归一化约定。必须通过伴随测试后才能将算子接入 CG：

```math
\frac{|\langle A x,y\rangle-\langle x,A^H y\rangle|}
{\max(|\langle A x,y\rangle|,|\langle x,A^H y\rangle|,\epsilon)}
<10^{-5}.
```

### 6.4 灵敏度图

优先使用与当前切片对应、且在推理时可获得的独立校准数据估计灵敏度图。如果没有独立校准数据，可从当前切片欠采样测量中的中心校准线构造低分辨率线圈图像，再进行平滑和 RSS 归一化。对低信号区域的分母添加保护项，避免除零。

不能使用全采样参考图像或未来切片数据估计输入侧灵敏度图，否则会引入数据泄漏，破坏流式推理实验的公平性。还应记录灵敏度图估计方式，并检查线圈灵敏度归一化是否与 SENSE 算子保持一致。

### 6.5 监督标签与数据隔离

训练标签采用全采样 `image_sos` 的幅度：

```python
target_mag = abs(image_sos[..., 0])
```

`image_coil` 可用于离线检查重建方向、尺度和配准情况，也可通过线圈 RSS 与 `image_sos` 进行一致性核验，但不得作为模型输入或历史缓存来源。训练、验证和测试时，所有参考图像仅用于计算幅度 L1 或幅度域评价指标；归一化 k-space DC Loss 与残差由模型复数输出和当前欠采样测量直接计算。

---

## 7. 优化目标、训练损失与物理一致性监控

本项目需要区分两个层次的目标：**Cascade 内部由 CG 求解的数据一致性子问题**，以及**训练阶段用于更新网络参数的监督损失**。CineVN 同样区分网络展开中的 CG 正则化最小二乘问题与端到端训练损失。不能将 CG 子问题中的先验项直接当作训练损失，也不能把监控残差误认为唯一训练目标。

### 7.1 Cascade 内部目标：数据一致性与图像先验约束

每个 Cascade 的 CG 子问题由两部分组成。第一部分是实际 k-space 测量的数据一致性；第二部分是当前 U-Net + CHM 输出的图像先验约束：

```math
\mathcal J_k(u)=
\underbrace{\frac{1}{2}\|A_tu-y_t\|_2^2}_{\text{数据一致性项}}
+
\underbrace{\frac{\lambda_k}{2}\|u-z_t^k\|_2^2}_{\text{网络图像先验约束项}}.
```

其中 $`A_t`$ 是包含多线圈灵敏度调制、二维傅里叶变换和当前帧 GRO 欠采样掩码的 SENSE 测量算子；$`y_t`$ 是实际采集到的欠采样 k-space；$`z_t^k`$ 是当前 Cascade 的单通道 U-Net/CHM 预测经相位保持后得到的复数参考图像。

第一项约束重建结果必须符合 MRI 采集测量。第二项约束 CG 更新不要偏离网络根据当前帧和历史帧生成的图像先验。严格来说，第二项是由学习型重建网络提供的**图像先验/近端约束**，而不是另一份独立测量数据；MRI 物理模型由 $`A_t`$ 和第一项体现。该目标与 CineVN 中 CG 模块采用的“测量数据拟合 + 接近当前网络估计”的正则化最小二乘形式一致。

对式子求导并令梯度为零，得到正规方程：

```math
(A_t^H A_t+\lambda_k I)u=A_t^Hy_t+\lambda_k z_t^k.
```

实际实现中使用有限步复数 CG 近似求解，并将解作为下一 Cascade 的输入。$`\lambda_k`$ 控制测量约束与网络先验之间的平衡，按 Cascade 独立学习并通过 Softplus 保证为正。

### 7.2 默认训练损失：归一化幅度 L1 + k-space DC Loss

当前 U-Net 只输出单通道幅度修正量，因此训练保留最终复数重建结果的幅度与全采样幅度标签之间的 L1 监督损失。设最终 Cascade 输出为 $`x_t^K`$，全采样幅度标签为 $`m_t^{GT}`$，有效帧集合为 $`\Omega`$：

```math
\mathcal L_{\mathrm{mag}}=
\frac{1}{|\Omega|HW}
\sum_{t\in\Omega}\sum_{h,w}
\left||x_t^K(h,w)|-m_t^{GT}(h,w)\right|.
```

在幅度监督之外，训练同时显式加入归一化 k-space 数据一致性（DC）损失，复用第 7.3 节定义的归一化残差 $`\mathcal R_{\mathrm{k}}`$：

```math
\mathcal L_{\mathrm{train}}
=\mathcal L_{\mathrm{mag}}
+\lambda_{\mathrm{dc}}\,\mathcal R_{\mathrm{k}}.
```

其中 $`\lambda_{\mathrm{dc}}`$ 是训练超参数 `trainer.lambda_dc`，默认值为 `0.1`，可通过 YAML 配置或命令行 `--set trainer.lambda_dc=...` / `--lambda-dc` 调整。DC 项直接使用未经幅值归一化的复数预测图像 $`x_t^K`$，在 `y_meas` 的物理尺度和相同的 FFT 归一化方式（`fft_norm`）下计算，并参与反向传播；$`A_t`$ 中的掩码保证该项只约束实际采集到的 k-space 位置。

其中 $`\Omega`$ 只包含有效帧，padding 出来的无效帧不参与幅度损失和 DC 损失。预测和标签必须采用相同的归一化尺度。标签使用全采样 `image_sos` 的幅度，不将 `image_sos` 或 `image_coil` 输入模型，也不写入历史队列。

### 7.3 归一化 k-space 残差与 DC Loss

训练和验证阶段默认同时计算并记录最终输出的归一化 k-space 测量残差：

```math
\mathcal R_{\mathrm{k}}=
\frac{\displaystyle\sum_{t\in\Omega}
\left\|A_t(x_t^K)-y_t\right\|_2^2}
{\displaystyle\sum_{t\in\Omega}\left\|y_t\right\|_2^2+\epsilon}.
```

这里的 $`A_t`$ 已包含当前帧的 GRO 欠采样掩码，因此残差只在实际采集到的 k-space 位置上计算。实现上复用 `kspace_residual_terms()` 同时得到该归一化残差，并保留 `valid_mask` 机制以排除无效帧。训练中该残差以 $`\mathcal L_{\mathrm{dc}}=\mathcal R_{\mathrm{k}}`$ 作为可反向传播的 DC Loss，与幅度 L1 按 $`\lambda_{\mathrm{dc}}`$ 加权求和；训练和验证日志分别记录 `mag_loss`、`dc_loss`、`weighted_dc_loss`（即 $`\lambda_{\mathrm{dc}}\cdot\mathcal L_{\mathrm{dc}}`$）和 `total_loss`，并保留原有 `mag_l1`、`kspace_residual` 等指标。若需要观察每个 Cascade 的收敛情况，也可额外记录 $`x_t^k`$ 对应的残差曲线。

### 7.4 与 CineVN 训练损失的关系

CineVN 原论文的 CG 模块采用数据一致性项与当前网络估计的正则化项构成的最小二乘目标；其端到端训练则使用幅度域 SSIM-loss 与复数域 $`\perp`$-loss，并通过可学习权重进行平衡。两者不是同一层次的目标。本项目沿用 CineVN 的 CG 数据一致性/网络先验思路，同时根据当前单通道幅度输出设计，在归一化幅度 L1 监督的基础上增加显式归一化 k-space DC Loss。

如果后续获得经过验证的复数全采样参考图像，可以考虑增加 CineVN 使用的复数域 $`\perp`$-loss，以单独约束相位误差；但当前 `image_sos` 只提供幅度标签，不能仅凭幅度标签计算复数相位损失。是否启用该项，应先确认 `image_coil` 与灵敏度图能够构造可靠的复数参考图像，再通过消融实验验证。不要在没有复数参考标签的情况下把 $`\perp`$-loss 写成已启用的默认项。

**注意：** 显式 k-space DC Loss 现已通过 `trainer.lambda_dc`（默认 `0.1`）加入训练总损失并参与反向传播，与 CG 内部每个 Cascade 的正规方程数据一致性项处于不同层次；若将 `lambda_dc` 设为 `0`，训练目标退化为仅幅度 L1 监督。调整该权重时仍需关注其与 CG 数据一致性可能产生的重复约束，并通过消融实验验证收益。

## 8. 训练、推理与配置要求

### 8.1 训练策略

数据集按患者、视频或 volume 划分训练集、验证集和测试集，禁止同一患者/序列跨集合泄漏。若序列轴对应真实时间维，则必须按时间戳升序处理；若当前实验仍使用 Z 轴切片作为代理序列，则按物理 Z 坐标升序处理。训练时可以打乱序列的顺序，但不能打乱同一序列内部的帧顺序。

首版训练过程中每个序列必须按帧顺序递推状态。每次更新参数时，训练目标为归一化幅度 L1 与加权归一化 k-space DC Loss 之和，并分别记录 `mag_loss`、`dc_loss`、`weighted_dc_loss` 和 `total_loss`（训练与验证日志分别使用 `train_` / `val_` 前缀）；原有的幅度域评价指标与 `kspace_residual` 仍保留。建议先完成以下递进实验：

1. **单帧基线**：关闭 CHM，只保留单通道 historyless 编码器、解码头和 CG 数据一致性，确认 SENSE 算子及 CG 本身能够正常训练。
2. **历史信息版本**：启用 CHM 和长度为 2 的历史队列，检查历史 patch 对齐、Frame History Router 与状态更新是否正确。
3. **级联结构对比**：比较不同 Cascade 数量、CG 迭代次数，以及完全共享、部分共享和阶段独立的参数设计。
4. **流式推理验证**：在 eval 模式下逐帧推理，检查输出是否严格满足只依赖当前帧和过去帧的因果约束。

训练初期先使用一个较短序列验证总损失与幅度 L1 能够下降、DC Loss 与 k-space 残差能够正常记录、梯度有限且无 NaN，再扩大数据规模。若训练需要截取连续帧片段，应明确片段起点的历史状态初始化方式；不能在训练中使用测试阶段无法获得的未来切片特征。

### 8.2 建议配置

建议新增 `configs/streaming_chm.yaml`，配置字段可按仓库现有格式组织。默认参数如下：

| 配置项 | 默认值 | 说明 |
|---|---:|---|
| `num_cascades` | 10 | 展开阶段数 `K` |
| `cg_iterations` | 3 | 每个 Cascade 的 CG 迭代次数 `J` |
| `history_length` | 2 | 历史队列长度 `L` |
| `use_chm` | true | 是否启用 Bottleneck 因果历史特征融合 |
| `input_channels` | 1 | 每帧单通道幅度输入，禁止拼接多帧通道 |
| `output_channels` | 1 | 输出单通道幅度修正量 |
| `patch_size` | 8 | Bottleneck 特征 patch 边长 |
| `search_window` | 5 | 以对应位置为中心的局部候选窗口边长（5×5） |
| `topk` | 5 | 每个 Query patch 在每个历史帧局部窗口中保留的匹配 patch 数 |
| `chm_position` | `bottleneck` | 每个 Cascade 只在 Bottleneck 放置一次 CHM |
| `share_chm_across_cascades` | false | 不同 Cascade 的 CHM 参数不共享 |
| `lambda_init` | 0.1 | 数据一致性权重初始化值 |
| `fft_norm` | ortho | 正交 FFT 归一化 |
| `sampling_type` | `gro` | 使用 CineVN 内置的 GRO 变密度 Cartesian 采样 |
| `trainer.lambda_dc` | 0.1 | 归一化 k-space DC Loss 权重 $`\lambda_{\mathrm{dc}}`$，总损失为 `mag_loss + lambda_dc * dc_loss` |

这些默认值用于建立可复现的首版实验，不代表已经通过超参数搜索得到最优结果。配置项应允许命令行覆盖。当前工程已整理为独立的 CHM-VN 项目，`configs/streaming_chm.yaml` 为唯一默认配置（原 CineVN 冗余代码与 `configs/cine.yaml` 已移除）。

### 8.3 工程接入顺序

在 CineVN 仓库中按以下顺序实施：

1. 核对当前分支的数据读取、模型注册、训练入口、FFT、GRO 采样和评价接口，新增数据适配器及单样本检查脚本。
2. 实现并测试单帧 SENSE 前向/伴随算子、复数 CG 和关闭 CHM 的单帧重建模型。
3. 实现单通道 historyless U-Net、仅位于 Bottleneck 的局部 CHM（State Align + History Router）、各 Cascade 参数独立的 CHM 模块和逐 Cascade 复数数据一致性模块，确保数学定义与前向代码一致。
4. 实现容量为 `L` 的帧级 FIFO 队列，每个队列项打包当前帧各 Cascade 的 Bottleneck 特征；实现 `step` 接口，再封装按时间/序列轴升序处理的 `forward_sequence`。
5. 新增 `configs/streaming_chm.yaml`，按功能接入 `prepare_streaming_chm.py` / `check_streaming_chm.py` / `train_streaming_chm.py` / `evaluate_streaming_chm.py` / `infer_streaming_chm.py`（原 `run_CineVN.py` 已随冗余代码清理移除）。
6. 添加单元测试、因果性测试和可复现的训练/推理配置，保留原 CineVN 作为基线。

不要在未核实当前仓库接口的情况下臆造参数名或覆盖原有训练入口。具体命令应以仓库实际的参数解析器为准，并在实现完成后补充到本文档。

---

## 9. 实验评价与验收标准

| 检查项 | 验收要求 |
|---|---|
| 数据读取 | 示例序列张量形状符合约定，输出重建结果为 `[B,15,448,256]`；U-Net 单帧输入为 `[B,1,448,256]`，无重复 batch 维或意外 squeeze |
| FFT 与 SENSE | 随机复数输入的伴随内积相对误差小于 `1e-5`；确认 FFT 仅作用于切片平面 |
| CG 正确性 | 单线圈、单位灵敏度、全采样且正交 FFT 的测试结果与解析解 $`(A^H y + \lambda z)/(1+\lambda)`$ 一致；混合零残差 batch 无 NaN，且与逐样本求解一致 |
| 数据一致性流程 | 每个 Cascade 先生成 $`z_t^k`$，再求解正规方程；CG 初值为 $`z_t^k`$，解作为 $`x_t^{k+1}`$ |
| CHM | 每个 Cascade 仅在 Bottleneck 调用一次；局部候选严格限定为对应网格位置周围 5×5 patch；Top-k 默认取 5；边界候选和无效历史被屏蔽；不同 Cascade 的 CHM 参数不共享；第一帧无历史时正确旁路 |
| 历史状态 | 当前帧全部 Cascade 完成后，只向 FIFO 写入一次；每个队列项包含各 Cascade 的 Bottleneck 特征；FIFO 长度不超过 `L`；sequence/volume 切换时清空；无效填充帧不写入 |
| 因果性 | 固定 GRO 掩码和随机种子，在 eval 模式扰动未来帧原始输入并从预处理开始重跑，当前及更早帧的输出保持不变 |
| 接口一致性 | 逐帧调用 `step` 与 `forward_sequence` 的输出一致；状态重置后不存在跨 volume 污染 |
| 可训练性 | 至少连续处理 3 帧后执行反向传播，检查单通道编码器、State Align、FHR、各解码头和 $`\rho_k`$ 的梯度有限；历史缓存不保留计算图 |
| 重建效果 | 在相同患者划分、掩膜和归一化条件下，比较 CineVN 基线、关闭 CHM 的版本和完整 CHM 版本 |
| 资源开销 | 记录峰值显存、首层延迟、稳态单层延迟、参数量和吞吐量，并注明 GPU/CPU 型号及测试设置 |

建议默认报告幅度 L1、幅度 PSNR、SSIM、NRMSE 和归一化 k-space 测量残差。训练目标为归一化幅度 L1 与加权 k-space DC Loss 之和，日志中同时记录 `mag_loss`、`dc_loss`、`weighted_dc_loss` 和 `total_loss`；k-space 测量残差同时作为 DC Loss 和物理一致性监控指标。对于流式模型，还应分别报告首帧启动延迟和有历史状态后的稳态延迟。所有方法必须使用相同的数据划分、欠采样掩膜和归一化方式；比较时应注明基线是否使用了未来切片信息。

---

## 10. 推荐消融实验

为了验证模型各组成部分是否真正带来收益，建议至少完成以下消融：

| 实验版本 | 结构变化 | 主要验证问题 |
|---|---|---|
| Baseline | 原始 CineVN | 提供原模型参考性能 |
| SENSE + CG | 当前帧重建，不使用 CHM | 验证物理数据一致性模块和单帧网络 |
| CHM-1 | 启用 Bottleneck CHM，历史长度为 1 | 验证单帧历史信息是否有效 |
| CHM-2 | 启用 Bottleneck CHM，历史长度为 2 | 验证增加第二帧历史信息是否有收益 |
| Global vs Local | 局部 5×5 搜索与全局 patch 搜索对照（仅作研究消融） | 验证局部搜索对性能和计算量的影响 |
| No-State-Align | 移除 State Align Block | 验证历史 patch 匹配与隐式对齐的作用 |
| No-FHR | 移除 Frame History Router | 验证跨帧通道路由的作用 |
| Shared decoder | 所有 Cascade 共用解码头 | 与阶段独立解码头比较参数共享策略 |
| Different CG steps | 改变每阶段 CG 迭代次数 | 分析数据一致性精度与运行开销的关系 |

除最终重建指标外，应同时观察 k-space 残差和推理延迟。若 CHM 提高 PSNR/SSIM 但显著增加延迟，或 k-space 残差恶化，需要结合任务需求分析，而不能只依据单一指标判断模型优劣。

---

## 11. 参考实现与文献

- Ghasemabadi et al., “Learning Truncated Causal History Model for Video Restoration,” NeurIPS 2024： [论文 PDF](https://papers.nips.cc/paper_files/paper/2024/file/309fd617a4168d592e543690fbd094db-Paper-Conference.pdf)。本项目 CHM 的 State Align Block、Top-k patch alignment 和 Frame History Router 以该论文为设计依据。
- [TURTLE 官方 PyTorch 实现](https://github.com/Ascend-Research/Turtle)：用于核对 CHM 及整体视频因果架构的工程实现。
- [CineVN 官方仓库](https://github.com/marcvornehm/CineVN)：欠采样掩码沿用该项目的 GRO 模式，当前工程已将所需 GRO 实现最小化移植到 `src/streaming_chm/gro.py`（保留原版权声明，与原实现输出逐元素一致）。

---

## 12. 交付内容

最终实现应至少包含：

- `streaming_chm` 模型及对应配置文件；
- 单层 SENSE 前向/伴随算子和复数 CG 实现；
- 单通道 U-Net、每个 Cascade 独立且仅位于 Bottleneck 的局部 CHM、级联解码头和帧级 FIFO 历史状态队列；
- 数据检查、伴随测试、CG 测试、CHM 测试和因果性测试；
- 可复现的训练与逐帧推理配置；
- 与原 CineVN、无 CHM 版本之间的实验对比结果。

README 中应明确区分已经运行通过的测试、仅在合成数据上完成的验证、真实 MRI 数据实验结果和仍未验证的功能。不要将尚未运行的实验写成已取得的结果。

---

## 13. 实现与验证记录（本次交付）

本节只记录实际已实现并运行通过的内容，不改变前文规范。

### 13.1 新增文件

| 路径 | 作用 |
|---|---|
| `src/streaming_chm/fft_sense.py` | 中心化正交 FFT、单层/多线圈 SENSE 前向与伴随算子、仅用当前帧已测中心校准线的灵敏度图估计 |
| `src/streaming_chm/cg.py` | 批量复数 CG（逐样本收敛控制、非正曲率/非有限值报错、保留梯度） |
| `src/streaming_chm/chm.py` | 轻量化局部 CHM：按局部候选索引 gather 的 `5×5` State Align（仅对 25 个候选计算相似度与融合，正常前向不构造 `N×N` 相似度矩阵）+ 每 `(query patch, head, history frame)` 独立 Top-k + patch-token Frame History Router，结构参考 [TURTLE](https://github.com/Ascend-Research/Turtle/blob/main/basicsr/models/archs/turtle_arch.py) 并按本文档改为局部窗口与逐帧 Top-k |
| `src/streaming_chm/unet.py` | 单通道 historyless U-Net：按第 4.2 节编码器定义 Stem `1→16`（不下采样）、Down1 stride2 `16→24`、Down2 stride2 `24→32`、Bottleneck 两个双卷积残差块（32 通道）；解码器对称上采样 `32→24→16` + skip 融合 + `1×1` 线性头 `16→1` |
| `src/streaming_chm/history.py` | 帧级 FIFO 历史状态、`FrameHistory`（入队 detach、切换序列清空、无效帧不入队） |
| `src/streaming_chm/model.py` | `StreamingCHM`：每 Cascade 独立 `CHM_k`、可学习 `rho_k`/`lambda_k`、`step` 与 `forward_sequence` |
| `src/streaming_chm/data.py` | LabMRI HDF5 数据适配、8:1:1 清单读写与数据校验、按 volume 划分、观测数据准备 |
| `src/streaming_chm/gro.py` | 从原 CineVN 最小化移植的 GRO 采样实现（`GROParam`/`GRO`/`GROMaskFunc`，保留版权声明，输出与原实现逐元素一致） |
| `src/streaming_chm/losses.py`、`metrics.py` | 归一化幅度 L1、归一化 k-space DC Loss（复用 `kspace_residual_terms()` 残差计算）、L1/PSNR/SSIM/NRMSE 指标 |
| `configs/streaming_chm.yaml` | 默认配置（字段对应第 8.2 节） |
| `prepare_streaming_chm.py` / `check_streaming_chm.py` / `train_streaming_chm.py` / `evaluate_streaming_chm.py` / `infer_streaming_chm.py` | 按功能拆分的根目录入口脚本；均支持 `--config`、`--set key=value`、`--device`、`--data-root` 覆盖配置 |
| `tests/test_streaming_chm.py` | 33 项 `unittest` 测试（无新增测试依赖） |

实现约定补充：
- GRO 掩码使用本地 `src/streaming_chm/gro.py` 中的 `GROMaskFunc`（从原 CineVN 最小化移植，已与原实现逐元素比对一致），`acceleration=8`、`sampling_type=gro`；掩码种子为 `sha256(f"{mask_seed}:{volume_id}:{'fixed'|epoch}")` 前 8 位十六进制对 `2^31-1` 取模。验证/测试使用 `epoch=fixed`，训练按 epoch 变化；该种子及配置写入 `runs/.../config.yaml`、checkpoint 与评估 JSON。
- 灵敏度图只由当前帧 `mask * kData` 的中心 `calib_lines` 条相位编码线低分辨率重建并平滑、RSS 归一化，不读取全采样参考图或未来帧。
- 单通道 U-Net 按第 4.2 节编码器定义实现：`Input 1×448×256 → Stem 1→16（16×448×256）→ Down1 stride2 16→24（24×224×128）→ Down2 stride2 24→32（32×112×64）→ Backbone 两个双卷积残差块（32×112×64）`，Bottleneck 为 32 通道，因此 CHM 的 `dim=32`（4 头，每头 8 通道）。解码器对应为：Up1 上采样 `32→24` 并拼接 Down1 特征（24 通道），Up2 上采样到原尺寸并拼接 Stem 特征（16 通道），融合到 16 通道后由 Head 的 `1×1` 卷积 `16→1` 输出单通道幅度修正量。第 4.4 节表格已同步为同一结构。
- State Align 的计算局部化：`local_candidate_index` 为每个 Query patch 生成 `search_window^2`（5×5 时 25 个）候选 patch 索引与越界有效标记，前向只对这些候选计算相似度、Top-k 与加权 Value 融合；`return_attn=True` 的完整 `N×N` 权重矩阵仅作测试/诊断用，在正常前向路径中不构造。默认配置下每个历史帧每个头相似度分数由 `112×112=12544` 降为 `112×25=2800`（Router 仍为 patch-token 全局注意力，整体复杂度并非等比例下降）。
- Top-k 语义明确为：对每个 `(Query patch, attention head, 历史帧)` 独立取 Top-k（默认 `k=5`）。State Align 仅在当前历史帧的局部候选内做加权 Value 融合，并把全部 patch 结果还原（unpatchify）为该历史帧的一张完整对齐特征图；此处不做跨历史帧融合。当 `history_length=L=2` 时，每个 Query patch 在每个注意力头中最多可汇总 `L×k=10` 个局部匹配候选。最终跨帧融合在 Frame History Router 中完成：用当前 Bottleneck 特征生成 Q，用各历史帧对齐特征图生成 K/V 进行路由/注意力融合，再经 $`W_O`$ 残差注入当前特征。边界有效候选少于 `k` 时使用实际有效候选（无效槽位在 Softmax 前被屏蔽，权重严格为 0）。

### 13.2 运行命令

```bash
conda activate cinevn
python -m unittest tests.test_streaming_chm -v
python prepare_streaming_chm.py --config configs/streaming_chm.yaml
python check_streaming_chm.py --file ../data/<volume>.h5
python train_streaming_chm.py --config configs/streaming_chm.yaml
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best.pt --split test
python infer_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best.pt --split test
```

训练/评估常用覆盖示例：`--set model.use_chm=false`（无 CHM 基线）、`--set trainer.epochs=2`、`--set trainer.lambda_dc=0.05`（调整 k-space DC Loss 权重）、`--set data.acceleration=8`、`--set data.max_frames=5`。各入口脚本与测试会自动把 `src` 加入 `sys.path`。原 CineVN 的入口、预处理、训练/推理包、旧配置与 checkpoint 已清理，不再依赖 `cinevn` 包。

### 13.3 已运行通过的测试（环境：RTX 4060 Laptop GPU / CUDA，PyTorch 2.0.1+cu118，Python 3.10.22）

- `python -m unittest tests.test_streaming_chm -v`：**33 项全部通过**，覆盖数据读取与真实 HDF5 FFT/RSS 一致性、GRO 掩码复用与确定性、volume 级划分、8:1:1 精确划分（155 个文件 → train 124 / val 15 / test 16）与可复现性、`prepare_dataset` 清单生成与每划分模型输入形状/有限性检查、CLI 通过 manifest 读取划分、掩码种子可复现性、未测位置/未来帧不影响当前测量与灵敏度图、FFT 往返、SENSE 伴随误差 `<1e-5`、CG 解析解一致、混合零残差 batch 与逐样本一致、非正曲率报错、U-Net 编码器严格符合第 4.2 节（含 Stem，`1→16→24→32` 加两个 32 通道残差块，Bottleneck 32 通道，解码 `32→24→16→1`）、CHM 局部 `5×5` 窗口/边界裁剪/Top-k=5/越界屏蔽/历史为空旁路/参数按 Cascade 不共享、局部候选 gather 的 `local_sim` 形状 `[B, heads, N, 25]` 且与完整掩码参考实现的输出数值等价、FIFO 每帧只入队一次且 detach/无效帧不入队/切换序列清空、`step` 与 `forward_sequence` 一致、从预处理开始扰动未来帧时当前及更早帧输出不变、CHM 开关行为、连续 3 帧反向传播梯度有限且编码器/各解码头/各 CHM/各 `rho_k` 均有有限非零梯度、联合训练损失公式与梯度（含 `lambda_dc` 加权 DC Loss、`valid_mask` 排除无效帧）、真实示例 `[1,15,448,256]` 全序列前向。
- `check_streaming_chm.py`：真实数据 `ifft2c` 与 `image_coil` 相对误差 `1.40e-7`，RSS 与 `image_sos` 相对误差 `5.15e-8`；当前含 Stem 结构默认模型参数量 `363,196`（10 Cascade，无 CHM 为 `279,636`）；首帧输出形状 `[1,448,256]` 且有限；GRO 每帧 32 条相位线（256/8）。

### 13.4 真实示例数据冒烟实验（仅冒烟，不构成性能结论）

设置：训练 1 个 volume 的前 5 帧、2 epoch；在同一验证 volume 的 15 帧上做逐帧流式评估；`acceleration=8`、`calib_lines=16`、当时默认 3 Cascade / 3 CG 迭代 / `history_length=2`（当前默认 10 Cascade）。示例数据的 `15` 为 Z 轴切片索引，仅作为有序代理序列使用，**不等同于真实动态 MRI 时间帧**。日志与 checkpoint 位于 `runs/streaming_chm_smoke/` 与 `runs/streaming_chm_smoke_nochm/`。

| 版本 | 参数量 | 首帧延迟(ms) | 稳态单帧(ms) | 吞吐(fps) | 峰值显存(MB) | mag_l1 | PSNR | SSIM | NRMSE | kspace_residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CHM（history=2） | 20,382 | 207.16 | 67.38 | 13.04 | 433.25 | 471.77 | 17.364 | 0.5495 | 0.7673 | 0.005494 |
| 无 CHM | 13,218 | 218.76 | 46.90 | 17.14 | 433.21 | 471.77 | 17.364 | 0.5495 | 0.7673 | 0.005494 |

说明：表中参数量、延迟与指标为加入 U-Net Stem 与大通道结构前的历史测量记录（当时 `CHM=20,382`、`无 CHM=13,218`）；当前含 Stem 结构（10 Cascade）参数量为 `363,196` / `279,636`，延迟与指标需重新测量。仅 2 epoch × 5 帧的训练远未收敛，两版本指标基本一致，不能据此判断 CHM 的重建收益；本表只验证了训练/评估流程可运行、指标与资源开销可记录。将 State Align 改为局部候选 gather 后，模型输出与优化前数值等价（测试验证），说明局部化改写没有改变模型语义；每个历史帧每个头的匹配相似度计算量由 `N²=12544` 降为 `N×25=2800`，但 Router 仍为 patch-token 全局注意力，且 gather 有额外显存带宽开销，整体延迟不会等比例下降。本次为单次测量，GPU 频率/预热对延迟影响明显（同一设备此前重复测量已出现数倍波动），延迟数据仅作流程记录，不用于性能结论；正式对比需要预热并多次统计。

### 13.5 仍未验证的内容

- 全量 155 个示例 volume 的完整训练与收敛后精度对比（当前已完成 8:1:1 划分、数据校验和少量 volume 的冒烟训练/推理，全量 124 个训练 volume 的完整训练尚未运行）；
- 真实具有时间维度的动态/电影 MRI 数据上的时间保真度与收益；
- 原始 CineVN 预训练模型在同一数据上的重跑（其输入需要 OCMR 风格 ISMRMRD/预处理产物，本次未改原流程，故未运行该对比）；
- 多 Cascade/CG 次数/共享策略/`history_length`/局部与全局搜索等第 10 节消融实验；
- 所有历史帧合并后统一 Top-k（global Top-k）与当前“每历史帧独立 Top-k”的消融对比（当前默认按 README 4.3 节保持每历史帧独立 Top-k，未实现 global Top-k 开关）；
- 相位修正、复数输出头、真实复数参考标签与 $`\perp`$-loss；
- 其他 GPU/CPU 型号与多卡 DDP 行为。

---

## 14. 数据集划分、预处理与训练/推理使用说明

### 14.1 数据集划分（train : val : test = 8 : 1 : 1）

数据默认位于项目上级目录 `../data/`（`configs/streaming_chm.yaml` 中 `data.root: ../data`，也可用 `--data-root` 覆盖），共 155 个 `.h5` volume。划分脚本按文件名的固定随机种子（默认 42）打乱后按 volume 切分，保证每个 volume 只出现在一个集合中：

| 划分 | 文件数 | 比例 | 清单文件 |
|---|---:|---:|---|
| train | 124 | 80.0% | `splits/train.txt` |
| val | 15 | 9.7% | `splits/val.txt` |
| test | 16 | 10.3% | `splits/test.txt` |

生成文件：
- `splits/split_manifest.json`：划分比例、种子、各集合文件名及计数；
- `splits/train.txt`、`splits/val.txt`、`splits/test.txt`：每行一个文件名；
- `splits/prepare_report.json`：数据形状统计和每个划分的模型输入检查结果。

数据形状统计（已由 `prepare` 校验全部 155 个文件）：`15×448×256×4` 82 个、`14×448×256×4` 71 个、`12×288×256×4` 1 个、`11×384×256×4` 1 个。训练/推理代码按 volume 逐条处理，自动适配不同帧数 T 和空间尺寸 H×W；四种形状的 Bottleneck `(H/4, W/4)` 均能被 `patch_size=8` 整除，无法整除时会明确抛出配置错误。已额外验证两个不同尺寸 volume（`12×288×256×4`、`11×384×256×4`）的完整序列前向输出形状和有限性正常。

说明：当前 HDF5 元数据中的患者 ID 为 `unknown_patient`，无法实现患者级分组，因此按 volume 级划分；若后续获得真实患者 ID，应改为按患者分组划分以避免同一患者跨集合泄漏。

### 14.2 数据预处理（H5 → 模型输入）

`src/streaming_chm/data.py` 负责将原始 H5 转为模型输入，无需额外生成约 10GB 的冗余缓存文件：

1. `prepare` 阶段校验每个 H5 的必需字段 `kData`、`image_sos`（以及可选的 `image_coil`）、形状和复数 dtype，并写入划分清单与报告；
2. 训练/推理时 `load_volume` 将 `kData (1,T,H,W,C)` 转为 `kspace [T,C,H,W]`，将 `image_sos` 转为 `target_mag [T,H,W] = abs(image_sos[...,0])`；
3. `generate_gro_mask` 调用本地移植的 `src/streaming_chm/gro.py` 中的 `GROMaskFunc`（`sampling_type=gro`，默认 `acceleration=8`），生成 `[T,1,H,W]` 掩码；
4. `prepare_observed_data` 计算欠采样测量 `y = mask * kspace`，并仅用当前帧已测中心校准线估计灵敏度图 `sens [T,C,H,W]`；
5. `prepare` 对 train/val/test 各抽取一个 volume 执行完整模型输入转换，形状和 `all_finite` 结果记录在 `splits/prepare_report.json`（本次三者均为 `all_finite=true`）。

重新划分并校验（会重建清单并覆盖旧清单）：

```bash
conda activate cinevn
cd /d/graduate_design/CHM-VN
python prepare_streaming_chm.py --config configs/streaming_chm.yaml --force
```

### 14.3 完整训练

训练入口为 `train_streaming_chm.py`，默认配置自动读取 `splits/split_manifest.json` 的 train（124 个 volume）和 val（15 个 volume）：

```bash
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
```

训练实现要点：
- 每个 volume 按帧顺序逐帧调用 `model.step`，显式维护长度 `history_length=2` 的 FIFO 状态，历史特征入队时 detach；
- 损失为归一化幅度 L1 与归一化 k-space DC Loss 的加权和：`total_loss = mag_loss + lambda_dc * dc_loss`，其中 `normalize_for_loss=true` 按帧最大幅度归一化幅度项，`trainer.lambda_dc` 默认 `0.1`。DC 项复用 `kspace_residual_terms()`，使用未经幅值归一化的复数预测图像，与 `y_meas` 保持相同物理尺度和 `fft_norm`，仅约束已采样 k-space 位置并保留 `valid_mask`，完整参与反向传播；
- Adam 优化器，逐帧反向传播并在每个 volume 上累积梯度后更新参数，带梯度裁剪；
- 每个 epoch 在 val 划分上计算幅度域指标、`kspace_residual` 及 `mag_loss`、`dc_loss`、`weighted_dc_loss`、`total_loss`（训练和验证日志分别使用 `train_` / `val_` 前缀），分别保存 `runs/streaming_chm/checkpoints/best.pt`、`last.pt`、`metrics.jsonl` 和解析后的 `config.yaml`。

注意日志尺度：`train_mag_l1` 与 `train_mag_loss` 为归一化 L1；`val_mag_l1` 为原始幅度尺度，比较趋势时应使用 `val_mag_l1_norm` 或 `val_mag_loss`；`dc_loss` 与 `kspace_residual` 均为归一化 k-space 残差，`weighted_dc_loss = lambda_dc * dc_loss`，`total_loss = mag_loss + weighted_dc_loss`。

小规模冒烟命令（只使用 1 个训练 volume、前 5 帧，2 epoch）：

```bash
python train_streaming_chm.py --device cuda \
  --output-dir runs/streaming_chm_manifest_smoke \
  --epochs 2 \
  --set data.max_frames=5 \
  --set data.max_train_volumes=1 \
  --set data.max_val_volumes=1
```

无 CHM 基线：

```bash
python train_streaming_chm.py --device cuda --set model.use_chm=false \
  --output-dir runs/streaming_chm_nochm
```

其他常用覆盖：`--epochs N`、`--lr 1e-3`、`--set data.acceleration=8`、`--set data.calib_lines=16`。

此前已实际运行 manifest 驱动的冒烟训练（为加入 U-Net Stem 前的结构）：`[split] manifest counts: train=124 val=15 test=16`，`[split] using train=1 val=1`，参数量 `20,382`；2 epoch 后训练日志与 checkpoint 保存正常（产物位于 `runs/streaming_chm_manifest_smoke/`）。当前含 Stem 结构（10 Cascade）参数量为 `363,196`，需重新执行上述冒烟/完整训练命令确认；**全量 124 个 volume 的完整 5 epoch 训练尚未在本轮运行**，需要你在 GPU 上执行上述完整训练命令。

### 14.4 推理与评估

`evaluate` 与 `infer` 均基于同一套逐帧流式推理代码（`model.step` 顺序递推 FIFO 状态），支持 `--split val|test` 或 `--files <volume.h5...>` 指定数据。

评估（输出指标与资源 JSON，不强制保存预测文件）：

```bash
python evaluate_streaming_chm.py \
  --checkpoint runs/streaming_chm/checkpoints/best.pt \
  --split test \
  --device cuda \
  --output runs/streaming_chm/test_metrics.json
```

推理（保存每个 volume 的幅度预测 `.pt`，包含 `pred_mag [T,H,W]`、`target_mag`、`volume_id`）：

```bash
python infer_streaming_chm.py \
  --checkpoint runs/streaming_chm/checkpoints/best.pt \
  --split test \
  --device cuda \
  --save-preds runs/streaming_chm/infer_preds \
  --output runs/streaming_chm/infer_metrics.json
```

进一步常用选项：
- 只推理少数 volume：`--max-volumes 1` 或 `--files ../data/<volume>.h5`；
- 指定完整帧：若加载的 checkpoint 配置里有 `data.max_frames`，用 `--set data.max_frames=null` 覆盖；
- 兼容不同模型配置：`--set model.use_chm=false` 仅应与对应无 CHM checkpoint 配置一起使用。

本次已使用 manifest 划分的 test 第一个 volume（`unknown_workId_LabMRI_T1SE_154118_00.h5`，15 帧）实际运行 `infer` 冒烟：
- 输出文件：`runs/streaming_chm_manifest_smoke/infer_preds/unknown_workId_LabMRI_T1SE_154118_00.pt`；
- 指标 JSON：`runs/streaming_chm_manifest_smoke/infer_metrics.json`；
- 该次冒烟结果为 `mag_l1=325.06`、`PSNR=18.684`、`SSIM=0.4353`、`NRMSE=0.7081`、`kspace_residual=0.004882`（仅 2 epoch × 5 帧训练，远未收敛，仅证明推理流程可运行，不作为最终性能结论）。

---

## 15. 整理后的项目结构

原 CineVN 的冗余代码（`run_CineVN.py`、`run_inference_mrd.py`、`run_pics.py`、`run_preprocessing.py`、`configs/cine.yaml`、`cinevn_dirs_template.yaml`、`data_attributes/`、`evaluation/`、`fig/`、`models/`、`src/bart`、`src/cinevn`、`src/cinevn_pl`、`src/helpers`、`src/sampling_patterns`、`requirements_core.txt`）已清理。原实现中 CHM-VN 仍需的 GRO 采样逻辑已最小化移植到 `src/streaming_chm/gro.py`，并与原 CineVN 实现逐元素比对一致；`LICENSE.md` 保留用于移植代码的版权声明。

整理后的项目结构：

```text
CHM-VN/
├─ configs/
│  └─ streaming_chm.yaml        # 唯一默认配置
├─ splits/
│  ├─ split_manifest.json       # 8:1:1 volume 划分清单（124/15/16，seed=42）
│  ├─ train.txt / val.txt / test.txt
│  └─ prepare_report.json       # 数据形状统计与模型输入检查
├─ src/streaming_chm/
│  ├─ model.py                  # StreamingCHM：逐帧 step / forward_sequence
│  ├─ chm.py                    # 局部 5×5 State Align + Top-k + Frame History Router
│  ├─ unet.py                   # 单通道 historyless U-Net（第 4.2 节结构）
│  ├─ fft_sense.py              # 中心化 FFT、SENSE 前向/伴随、灵敏度估计
│  ├─ cg.py                     # 复数 CG 数据一致性
│  ├─ history.py                # 帧级 FIFO 状态
│  ├─ data.py                   # HDF5 适配、划分清单、GRO 掩码、观测数据准备
│  ├─ gro.py                    # 从 CineVN 最小化移植的 GRO 采样
│  ├─ losses.py                 # 归一化幅度 L1 与归一化 k-space DC Loss
│  ├─ metrics.py                # L1/PSNR/SSIM/NRMSE
│  ├─ config.py                 # 配置加载/覆盖、路径、设备、随机种子、模型构建、划分读取
│  ├─ prepare.py                # run_prepare 数据处理命令 + prepare_volume 单 volume 输入准备
│  ├─ check.py                  # run_check 数据/单帧模型基础检查
│  ├─ training.py               # run_train 训练与验证循环
│  ├─ evaluation.py             # run_evaluate 流式评估与推理（evaluate/infer 共用）
│  └─ __init__.py
├─ tests/test_streaming_chm.py  # 33 项 unittest
├─ prepare_streaming_chm.py     # 数据处理入口
├─ check_streaming_chm.py       # 数据与单帧模型基础检查入口
├─ train_streaming_chm.py       # 训练入口
├─ evaluate_streaming_chm.py    # 评估入口
├─ infer_streaming_chm.py       # 推理入口
├─ requirements.txt             # h5py, numpy, PyYAML, torch, torchmetrics
├─ pyproject.toml               # CHM-VN 项目元信息
├─ LICENSE.md                   # 移植代码版权声明
└─ README.md
```

原 `run_streaming_chm.py` 已删除并拆分为根目录下 5 个独立功能脚本（`prepare_streaming_chm.py`、`check_streaming_chm.py`、`train_streaming_chm.py`、`evaluate_streaming_chm.py`、`infer_streaming_chm.py`），每个脚本内置自己的参数解析；具体逻辑仍按职责拆分到 `config.py`（配置/模型构建/划分读取）、`prepare.py`（数据处理）、`check.py`（基础检查）、`training.py`（训练）和 `evaluation.py`（评估与推理）。

原始 HDF5 数据默认位于项目上级目录 `../data/`（约 11GB，不纳入仓库；若放回项目内 `data/`，设置 `data.root: data` 即可）。

清理与拆分后已重新运行 `python -m unittest tests.test_streaming_chm -v`，**33 项测试全部通过**；`prepare`、`check`、`train`、`infer` 子命令均已实际冒烟运行通过。当前代码只依赖 `torch`、`torchmetrics`、`numpy`、`h5py`、`PyYAML`。
