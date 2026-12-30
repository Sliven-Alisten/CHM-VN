# CHM-VN�������ʷ��ģ����������һ���Ե� MRI ��֡�ؽ�

���� [CineVN](https://github.com/marcvornehm/CineVN) ��չ��ʽ�ؽ������ [TURTLE](https://github.com/Ascend-Research/Turtle) �������ʷ��ģ˼�룬CHM-VN ����������ؽ�����ʷ֡������ǰ֡�ָ���

## ��Ŀ�ṹ�뻷��

���밴��;���ã���ڽű����ڲֿ��Ŀ¼��ģ��ʵ�ּ����� `src/streaming_chm/`��

```text
configs/                 Ĭ������������ʵ������
src/streaming_chm/       ģ�͡�CHM��CG/SENSE�����ݡ�ѵ��������ʵ��
tests/                   ��Ԫ����
splits/                  ���ݻ����嵥��׼������
exp02_150ep/             ��ʷʵ���¼
prepare_*.py             ����׼���������
train_*.py               ѵ�����
evaluate_*.py            �������
infer_*.py               �������
```

`runs/`������Ŀ¼�� Python �����Ѽ��� `.gitignore`�����н��Ӧд�� `runs/`����������־�� checkpoint ���Դ���ύ����ǰ������װ��ʽ��

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements.txt` �̶� PyTorch 2.0.x�������� CUDA 11.8 wheel ������CPU �����ɰ� PyTorch �ٷ���װ�����滻��Ӧ wheel��

��ǰ�汾����ɣ�˫ͨ������ U-Net��`complex_ri`������̬�ռ� U-Net �㼶��Ĭ�� `[16,32,64]`��2 ���²��������������ƶ� + ����Ӧ��ֵ + ��ʽƥ�����Ŷȵ�ƿ�� CHM����ֵ/���Ŷ�Ԥ�ȡ��� Cascade ���� CHM��DC Loss Ȩ�� 1.0����ѡ Gradient Loss������ѵ��ͳ���� HFEN/Gradient MAE/NMSE ���ۡ�������ʷ���ģʽ���� Query Patch �ֿ顢��ѡ AMP���Լ�Ĭ�����õ� CUDA Graph ��֡ѵ��/ǰ�������������̨����Ԥȡ���ɵ�ͨ������ģʽ�� `[16,24,32,48]`��3 ���²������ṹ�����������ڸ��֡�����δ�����κ��µ� 150 epoch ����ѵ�������� `exp02_150ep` �����ݻ���δ�Ķ�����ʷδ���ٵ� `exp03_no_chm_150ep` ��¼δ���뱾���ύ��

## 1. ����ܹ�

Ĭ�����ã�`configs/streaming_chm.yaml`����Ӧ B4 + DC=1.0����

```text
��ǰ���� y_t �� SENSE adjoint �� x_t^0 = A_t^H y_t
    �� ÿ�� Cascade���� 10 ����
������һ����ʵ��/�鲿���� scale�� �� Shared Encoder �� Bottleneck CHM �� History FIFO
                                                        ��
                                   ���� Decoder + ��ǰ֡ skip features
                                                        ��
                         ˫ͨ��ʵ/�鲿�в� �� z = x + delta_complex * scale
                                                        ��
                             ���� CG Data Consistency���̶� ��=0.1��5 ����
                                                        ��
                                                  x_t^{k+1}
    �� ���һ�����
�����ؽ� x_t^K �� Shared Encoder��ͬ��ʾ��һ������ detach �� FIFO д��һ��
```

- Ĭ�� 10 �� Cascade��ÿ�� CG �̶� 5 ����CG ����ϵ���̶�Ϊ `0.1`������ѵ��������Ҳ���� `lambda_dc` �ı䣩��
- ���� Encoder��ÿ�� Cascade ���� Decoder ����� CHM�������õ� Cascade �� CHM ��������
- Ĭ�����ˣ�`complex_ri`��`encoder_channels=[16,32,64]`��`num_pool_layers=2`��`input_channels=2`��`output_channels=2`��
- Ĭ�� CHM��`cosine` + `adaptive_threshold`����ֵ 0.60����� margin 0.10����� 4 ����ѡ��+ ��ʽƥ�����Ŷȣ�`confidence_temperature=0.10`��+ ��ֵԤ�ȡ�
- Ĭ����ʧ��`0.8*L1 + 0.2*(1-SSIM) + 1.0*DC_Loss + 0.0*Gradient_Loss`��

## 2. ͼ���ʾ����ѧ����

### 2.1 ���������߶�

�Ե�ǰ֡�������� SENSE ���� $A_t^Hy_t$��������ֻ�� H��W ά�� RMS �߶ȣ�ֹͣ�ݶȲ��������ޣ�

$$
s_t=\max\left(\sqrt{\mathrm{mean}_{H,W}\left|A_t^Hy_t\right|^2},\,10^{-6}\right).
$$

ʵ�����鲿������ȣ�����ͬһ�� $s_t$��

### 2.2 `complex_ri` ģʽ��Ĭ�ϣ�

����Ϊ `complex64` �� $x_t^k\in\mathbb{C}^{B\times H\times W}$���������룺

$$
x^{\mathrm{norm}}=\frac{x_t^k}{s_t},\qquad
\mathrm{input}=\mathrm{stack}\left[\Re(x^{\mathrm{norm}}),\,\Im(x^{\mathrm{norm}})\right]\in\mathbb{R}^{B\times2\times H\times W}.
$$

U-Net ���˫ͨ�� $\delta_t^k\in\mathbb{R}^{B\times2\times H\times W}$���ֱ��ʾ��һ��ʵ���в����鲿�в

$$
\Delta_t^k=\delta_{t,0}^k+i\delta_{t,1}^k,\qquad
z_t^k=x_t^k+s_t\Delta_t^k.
$$

`complex_ri` ģʽ�������ȷǸ��ضϡ���ǿ�ƻָ�ԭʼ��λ����Ԥ�ⵥͨ�����ȲвU-Net ʹ����ͨʵֵ `Conv2d` ��������ͨ����SENSE��FFT/IFFT��CG �� k-space ����һ����ʼ����ԭʼ�����߶��Ͻ��С�AMP ������˫ͨ������ת���� CG �̶�ʹ�� `float32/complex64`��

### 2.3 `magnitude` ģʽ����ƽ���ڱ�����

$$
m_t^k=|x_t^k|,\qquad
\mathrm{input}=\frac{m_t^k}{s_t}\in\mathbb{R}^{B\times1\times H\times W},
$$

$$
z_t^k=\max(m_t^k+s_t\delta_t^k,0)\cdot\frac{x_t^k}{|x_t^k|+\epsilon}.
$$

### 2.4 FIFO ����һ����

ÿ֡���һ�� CG ��ɺ�ʹ��**ͬһ**��ʾ���һ����ʽ���������ؽ������ֻд��һ�� FIFO �� detach��

$$
B_t=\mathrm{detach}\left(E_{\mathrm{bottleneck}}\left(\mathrm{enc}(x_t^K/s_t)\right)\right),
$$

���� `enc` �� `complex_ri` ��Ϊ `stack([Re, Im])`���� `magnitude` ��Ϊ `|x|/s`����ǰ֡��������ʷ֡������ȫһ�¡�

### 2.5 ��������һ����

$$
A_t(x)=M_t\odot\mathcal F(S_t\odot x),\qquad
A_t^H(y)=\sum_c\overline{S_{t,c}}\odot\mathcal F^{-1}(M_t\odot y_c).
$$

ÿ����⣺

$$
\min_u \frac12\|A_tu-y_t\|_2^2+\frac{0.1}{2}\|u-z_t^k\|_2^2
\iff (A_t^HA_t+0.1I)u=A_t^Hy_t+0.1z_t^k,
$$

�� $z_t^k$ Ϊ��ֵ���ִ�� 5 ������ CG���������������ֵ�ǰ��������ʹ�� complex64��������ʵ�� Hermitian �ڻ�������ֵ/�����ʼ�飬������ǰ֡����ͼ��FFT/IFFT �������� H��W��ʹ�����Ļ�������һ����

## 3. ��̬�ռ� U-Net �ṹ

������ `encoder_channels` �� `num_pool_layers` ��̬���죬ֻ��һ��������롣Ҫ�� `len(encoder_channels) == num_pool_layers + 1`��ÿ���㼶ʹ�� `3��3 Conv2d`��Residual Conv Block��`AvgPool2d(2,2)` �²�����nearest interpolation �ϲ�����Encoder-Decoder skip �ںϣ������Ϊ 1��1 ���Ծ�����

Ĭ�� `encoder_channels=[16,32,64]`��`num_pool_layers=2`��`image_representation=complex_ri`��2 ͨ������448��256 ʾ���ߴ磺

| �㼶 | �����ߴ磨ʡ�� batch�� |
|---|---|
| Input | 2��448��256 |
| Encoder0 (stem) | 16��448��256 |
| Down1 (AvgPool2d + block) | 32��224��128 |
| Down2 (AvgPool2d + block) | 64��112��64 |
| Bottleneck (2 �� Residual Conv Block) | 64��112��64 |
| Adaptive CHM | 64��112��64 |
| Decoder1 (nearest �� + conv + skip fuse) | 32��224��128 |
| Decoder0 (nearest �� + conv + skip fuse) | 16��448��256 |
| Output (1��1 linear) | 2��448��256 |

- ���� H/W������ƿ��Ϊ����ȡ���ֱ��ʣ�������ÿ����ʽ��ֵ��ʵ�� encoder skip �ĳߴ磬�������ָ���ȷ���� H/W��
- `normalization` ֧�� `groupnorm`��Ĭ�ϣ��� `instancenorm`��`activation` ֧�� `silu`��Ĭ�ϣ��� `leakyrelu`��б�� 0.01����
- ����ԭ `[16,24,32,48]`��`num_pool_layers=3` ��Ϊ�ɸ���ʵ�����ã�ͨ��ͬһ��̬������ʵ�֣���
- ����������ʱ�������������δ��֡��

## 4. Adaptive CHM

### 4.1 �ֲ���ѡ�����ƶ�

��ǰ���������ʷ֡����ͶӰΪ Q/K/V��������Ϊ���ص��� `patch_size��patch_size` patch��Bottleneck �߿����ϲ��뵽 `patch_size` ������padding mask ����������Ч��Ե patch����ÿ�� Query �ڶ�Ӧλ����Χ `search_window��search_window` �����ڼ�����ֻ gather �ֲ���ѡ��������ȫ�� N��N ����

��Ч��ѡҪ���ڴ����ڡ��� Query �Ľ����ǿա���Խ�硢��ʷ֡��Ч���������ƶ�ֻ�� Q/K ��ͬ��Ч�����ϼ��㣺

$$
\mathrm{dot}=\sum_{c,p\in\mathrm{both}} Q_{n,p,c}K_{q,p,c},\quad
\|Q\|=\sqrt{\sum_{c,p\in\mathrm{both}}Q^2},\quad
\|K\|=\sqrt{\sum_{c,p\in\mathrm{both}}K^2},
$$

$$
\mathrm{sim}(Q,K)=\mathrm{clamp}\left(\frac{\mathrm{dot}}{\|Q\|\,\|K\|+\epsilon},-1,1\right).
$$

������С��`<=1e-8`����ȫ�� padding��Խ���ѡ����Ч��ʷ֡�������Ρ�`similarity_type` ��֧��ԭ `scaled_dot_product`��

$$
\mathrm{sim}=\frac{\sum Q\odot K\odot\mathrm{both}}{\sqrt{C\cdot|\mathrm{both}|}}.
$$

### 4.2 ����Ӧ��ѡѡ��

��ÿ�� batch����ʷ֡��Query Patch �������㡣��ȡ��Ч�ֲ���ѡ������ƶ� $s_{\max}$������ͬʱ���㣺

$$
s_c\ge\tau_{\mathrm{thr}}\quad\text{��}\quad s_c\ge s_{\max}-\Delta_{\mathrm{margin}}
$$

�ĺ�ѡ���ٰ����ƶȱ������ `max_candidates=4` ������Ч��ѡ������Ϊ 0��1��2��3��4����ǿ�����ٱ���һ����Ҳ������Ч��ѡ���㡣`fixed_topk` ģʽ����ԭ Top-3 �߼���`topk=3`��softmax �����ƶȲ��� temperature ���ţ���Ч��ѡ����ʱ��ʵ����������

### 4.3 ��ѡ�ۺ�

$$
w_c=\mathrm{masked\_softmax}_{c\in\mathcal C}\left(\frac{s_c}{T}\right),\qquad
\widehat V_{i,n}=\frac{\sum_c w_c\,\mathrm{valid}_{c}\,V_{i,c}}
{\sum_c w_c\,\mathrm{valid}_{c}}.
$$

- ������Ч��ѡ�Ϲ�һ�������к�ѡ��Чʱ `weights=0`���ۺ�����Ϊ 0�������� NaN/Inf��
- ֻ��һ����Ч��ѡʱȨ���ϸ�Ϊ 1��
- �������ؼ���Ч���׹�һ��������߽� padding ϡ�ͣ�����ü���ԭ Bottleneck �ߴ磬���ü�ԭʼ MRI ��Ե��
- ȫ��/�ֲ�����ֿ�����ã�`patch_chunk_size`��Ĭ�� 1024���� `null` �رշֿ飩���ֿ���� Query Patch ά�з֣�����֤�ֿ�ǰ��������ݶ�һ�£���ֵ���е����ҹ�һ���� masked softmax �ڲ��̶� float32��

### 4.4 Temporal Router

Temporal Router ֻ��ͬһ Query λ�õ���ʷ֮֡����㣬�����ռ�ƥ��ɹ� mask ���룺

$$
a_{i,n}=\mathrm{masked\_softmax}_{i}\left(
\frac{q_n^\top k_{i,n}}{\sqrt{C\cdot|\mathrm{both}|}}+b_i
\right),\qquad
G_n=\sum_i a_{i,n}v_{i,n}.
$$

����Ч�ռ�ƥ�����֡��Ч����ʷ֡���ܲ���ʱ�� Softmax����ĳ Query ������ʷ֡����ƥ�䣬���λ����ʷ�����ϸ�Ϊ�㡣Router ����ִ���κ�ȫ�ֿռ�ע������

### 4.5 ��ʽƥ�����Ŷ����ſ�

��ÿ����ʷ֡/Query Patch��

$$
\mathrm{conf}_{i,n}=
\begin{cases}
\sigma\left(\dfrac{s_{\max}-\tau_{\mathrm{thr}}}{T_{\mathrm{conf}}}\right), & \text{������Чѡ�к�ѡ},\\
0, & \text{����Ч��ѡ}.
\end{cases}
$$

ͨ�� Temporal Router Ȩ�ؾۺϵõ��ۺ�ƥ�����Ŷȣ�

$$
C_n=\sum_i a_{i,n}\,\mathrm{conf}_{i,n},
$$

�ٰ��� patch padding ��ȫһ�µĲü���ԭ����ԭΪ Bottleneck �ռ�ߴ� `[B,1,H_b,W_b]`���ſ������������

$$
g=\sigma\left(\mathrm{Conv}_{1\times1}\left(
\mathrm{SiLU}\left(\mathrm{Conv}_{1\times1}([F,U,|F-U|])\right)\right)\right),
\qquad U=W_OG,
$$

$$
\boxed{F_{\mathrm{out}}=F+\alpha_k\cdot C\cdot g\odot U}.
$$

- `alpha_k` Ϊÿ����Ч Cascade ������ѧϰ��������ʼ��Ϊ 0.01��
- ���Ŷ�ֻ��һ�Σ����ظ������� confidence��
- ������ʷ��Ч���޿ɿ���ѡʱ����ʹ���ͶӰ�� bias��Ҳͨ�������������ϸ�֤ $F_{\mathrm{out}}=F$��
- `use_match_confidence=false` ʱ���Ŷ��˻�Ϊ����λ���Ƿ����ѡ�к�ѡ���Ŀ����� mask���پ� Router Ȩ�ؾۺϣ������ڶ�����֤��ʽ���Ŷȵ�Ч����

### 4.6 ���ƶ���ֵԤ��

���ã�`threshold_warmup_enabled: true`��`threshold_warmup_start_ratio: 0.05`��`threshold_warmup_end_ratio: 0.20`��`threshold_warmup_start_threshold: 0.0`��

ѵ������ $p=\mathrm{global\_step}/\mathrm{total\_updates}$��

- $p\le0.05$��ʹ�� cosine `fixed_topk`��ԭ Top-3 �߼������رվ�����ֵ����� margin ����ʽ���Ŷ����ƣ�`confidence_blend=0`�����Ŷ��˻�Ϊ�����ԣ���
- $0.05<p<0.20$����ֵ�� `threshold_warmup_start_threshold`��Ĭ�� 0.0����������Ŀ����ֵ 0.60��ͬʱ���ŶȻ��ϵ���� 0 �������� 1����������ֵ�����ŶȻ��ơ�
- $p\ge0.20$��ʹ��Ŀ����ֵ 0.60 ��������ʽ���Ŷȡ�
- ��ʼ��ֵĬ�� 0.0 ���������ƶȷ�Χ $[-1,1]$ �����/���� Q/K �������зֲ��� 0 ������ƣ���ͨ�� `threshold_warmup_start_threshold` ����Ϊ����ѵ����ͳ�Ƶĺ���ֵ����ֵ�Ӳ�ʹ�ò��Լ�ȷ����
- `global_step` ������ checkpoint �У�resume ��Ԥ�Ƚ��Ȱ�ͬһ��ʽ�ָ���`model.step(return_diagnostics=True)` �Է��� `effective_similarity_threshold` �� `chm_stage` ������ֶΣ�fixed_topk �׶���ֵΪ `null`��ramp/target Ϊ��ֵ����Ĭ��ѵ����־���������Щ�ֶΡ�
- ѵ���е���֤����ʽ��������ȷ����**�̶�Ŀ����ֵ����**�������� warmup�����������ȣ���
- ���� `threshold_warmup_enabled` �� `selection_mode=adaptive_threshold` ʱ����Ԥ�ȣ��̶� Top-3 ���ñ���������Ԥ�ȡ�

### 4.7 ָ�� Cascade ʹ�� CHM

`chm_cascade_indices: null` ��ʾȫ�� Cascade ʹ�� CHM������ `[0,1,2,3,4,5,6]` ��ʾǰ 7 ������ CHM���� 3 ��ֱ��ʹ�õ�ǰ֡ Bottleneck ��������������Ӧ CHM ��������������Ч CHM ��ȡͬһ����ʷ���գ�ÿ֡���� CG ��ɺ�ֻд��һ�� FIFO��`model.use_chm=false` ʱ��ȫ�ر���ʷ���㡢CHM ������ FIFO д�롣

### 4.8 �Դ�������

- �� Bottleneck Ϊ 1/4 �ֱ��ʣ�Ĭ�� 64 ͨ�������ռ� patch ��ԼΪ�� 1/8 �ֱ��ʵ� 4 ����CHM �����ֲ����������������� gather/topk/masked softmax��֧�ְ� Query Patch �ֿ飨Ĭ�� 1024��������ȫ��ע���������벻��Ҫ�������ơ�
- ѵ��Ĭ�Ϲر���ϣ�`trainer.debug_logging=false`����eager ·���� `return_diagnostics=False` ���� `model.step`��CUDA Graph ·���������ͳ�Ƽ������ۻ����������� GPU ͬ�������� `trainer.debug_logging=true` ʱ�ż��㲢д�� `debug_metrics.jsonl`��ѵ����־���������� attention matrix��
- ��ѡѵ�� AMP��`trainer.amp=true`��Ĭ�� false����U-Net ʹ�� autocast��CHM ��ֵ���㡢����ת���� CG ���� float32/complex64��
- ��һ�������Ż���Ĭ�����ã���`trainer.compile=true` ʱ������ߴ���ֵ�� CUDA ѵ����״��`H*W >= 65536`����֡��ѡȡ��� 3 ������ `(C,H,W)`��������Ԥ�� `3*448*256`��ʹ�� **CUDA Graph ������֡ѵ������**����֡ B=1 �� SENSE��10 Cascade �� Encoder/CHM/Decoder/CG����ʷ�������롢��ʧ�뷴�򴫲�һ������ÿ֡һ��ǰ��ط� + һ�η���طţ���ʷ FIFO �ڷ�����Ӻ���£���ֵ��� `check=False` ��������ͬ�������׶��ɹ̶� Top-K �л�������Ӧ��ֵʱ�ͷž�ͼ������ѡ��ģʽ���²�����״��С��AMP��`grad_diag_interval>0`��`compile=false` �򲶻�ʧ��ʱ�Զ�����ԭ eager ·������֤/����/������`_validate`��`evaluate_streaming_chm.py`��`infer_streaming_chm.py`���� `bypass_chm` / `wrong_history`�������ǰ��� CUDA Graph����֡����� eager ��ȫһ�¡����⣺ѵ��/��֤���ݼ���ʹ�ú�̨�߳�Ԥȡ HDF5 �� GRO ���벢 pinned �첽������ż�� H/W �� SENSE ʹ����λ�۵��ȼ����Ļ� FFT ·����CG ʹ��ʵ/�齻����ͼ������ѧУ���ṩ `check=False` �ӳټ�飻SSIM 7��7 ���Ⱥ˰� dtype/device �����Ҳ����ڲ����ڼ乹������������`estimate_sens_from_kspace` ���� `verbose=True` ʱͳ�� ACS �����ʣ�Ĭ�� `patch_chunk_size=1024`����ͨ�� `--set trainer.compile=false` �ر� CUDA Graph ���ٻ��С `patch_chunk_size` ������С�Դ档

## 5. ��ʷ FIFO ��ӿ�

```python
# ʾ��ӿڣ�ʵ��������Ŀ����ǩ����
A, AH = build_sense_operators(mask_t, sens_t)  # ��Ŀ��ͨ�� sense_forward/sense_adjoint ʵ��
ahy = AH(y_t)
scale = ahy.abs().square().mean((-2, -1), keepdim=True).sqrt().clamp_min(1e-6).detach()
x = ahy
for k in range(num_cascades):
    inp = stack([(x/scale).real, (x/scale).imag], dim=1)  # magnitude ģʽΪ |x|/scale
    feat, skips = shared_encoder(inp)
    if use_chm and k in active_chm_cascades and history_exists:
        feat = chm[k](feat, history_slots, schedule=...)
    delta = decoders[k](feat, skips)
    z = x + complex(delta[:, 0], delta[:, 1]) * scale  # magnitude ģʽ���Ǹ�+��λ����
    x = complex_cg(lambda v: AH(A(v)) + 0.1*v, ahy + 0.1*z, x0=z, steps=5)
if use_chm and valid:
    with torch.no_grad():
        final_inp = stack([(x/scale).real, (x/scale).imag], dim=1)
        memory = shared_encoder.encode_bottleneck(final_inp)
    state = fifo_push(state, memory.detach(), capacity=2)
return x, state
```

`step(y_t, mask_t, sens_t, state, frame_id, valid, sequence_id, return_diagnostics=False, warmup_progress=None, bypass_chm=False, history_lag=0)` ���ظ��� `[B,H,W]` ����״̬��`forward_sequence` ˳����� `step`������ `[B,T,H,W]`������ T �ϲ��� batch��FIFO �������ɹ��ؽ�����Ч֡������ CG ������ detach ���������� batch �����������л� `sequence_id` ��ն�Ӧ������ʷ����Ч֡����ӣ��ϸ������

## 6. ��ʧ����

����Ч֡����Ϊ $\Omega$��Ԥ���� GT �����Ը�֡ GT ���ֵ������ epsilon���õ� $p_t,g_t$��GT �߶Ƚ����ڼල�����ۡ�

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

- Ĭ�� `trainer.l1_weight=0.8`��`ssim_weight=0.2`��`lambda_dc=1.0`��`lambda_grad=0.0`���Ƽ� Gradient Loss ʵ��ʹ�� `lambda_grad=0.05`��
- DC Loss ����ԭ�ж��壬��ԭʼ�����߶ȼ����ұ����ݶȣ�ֻ����ѵ����ʧ�е� `trainer.lambda_dc`��CG �ڲ��̶�����ϵ����Ϊ 0.1��
- SSIM ʹ�ÿ�΢ 7��7 uniform window��data_range=1��Сͼ����ȷ�ܾ���
- `L1`��`SSIM`��`PSNR` ���㶨��������Э�鱣�ֲ��䣻GT ʼ���Ƿ��ȱ�ǩ��L1/SSIM �� `abs(pred_complex)` �� GT ֮����㣬�����첻���ڵĸ��� GT��
- `kspace_residual = sum_valid ||A_t x_t - y_t||^2 / (sum_valid ||y_t||^2 + eps)` Ϊȫ��������Ȩ��ϣ�����֡ DC Loss �ֿ����档

## 7. ���ò���

ΨһĬ������Ϊ `configs/streaming_chm.yaml`���� `MODEL_DEFAULTS`/`TRAINER_DEFAULTS` ��ȫһ�£����±�Ϊ��/����������壨����������ѵ���ֶ��������н���������

| ���� | Ĭ��ֵ |
|---|---|
| num_cascades / cg_iterations | 10 / 5 |
| CG lambda | �̶� 0.1����ѵ�������� |
| image_representation | `complex_ri`����ѡ `magnitude`�� |
| encoder_channels / num_pool_layers | `[16, 32, 64]` / 2 |
| input_channels / output_channels | 2 / 2��`complex_ri`����`magnitude` ���� 1/1 |
| normalization / activation | `groupnorm` / `silu`����ѡ `instancenorm` / `leakyrelu`�� |
| chm_cascade_indices | `null`��ȫ���� |
| history_length / patch_size / search_window | 2 / 3 / 5 |
| topk / max_candidates | 3 / 4 |
| similarity_type | `cosine`����ѡ `scaled_dot_product`�� |
| selection_mode | `adaptive_threshold`����ѡ `fixed_topk`�� |
| similarity_threshold / relative_margin | 0.60 / 0.10 |
| temperature / confidence_temperature | 0.10 / 0.10 |
| use_match_confidence | `true` |
| gate_alpha_init | 0.01 |
| threshold_warmup_enabled | `true` |
| threshold_warmup_start_ratio / end_ratio | 0.05 / 0.20 |
| threshold_warmup_start_threshold | 0.0 |
| patch_chunk_size | 1024��`null` �رշֿ飩 |
| use_local_align / use_temporal_router / use_gate | `true` / `true` / `true` |
| fft_norm / sampling_type | `ortho` / `gro_acs`��ʵ��Ƿ������ `data.sampling_mode` ���ƣ� |
| l1_weight / ssim_weight | 0.8 / 0.2 |
| lambda_dc / lambda_grad | 1.0 / 0.0 |
| epochs / optimizer / lr / min_lr / weight_decay | 150 / AdamW / 3e-4 / 1e-6 / 1e-4 |
| warmup_fraction / scheduler / grad_clip | 0.05 / cosine / 1.0 |
| amp / compile / grad_diag_interval | `false` / `true` / 0��0 �رյ�Ƶ�����ݶ���ϣ�`compile` ������֡ѵ��/���� CUDA Graph ���٣�С�ߴ�/AMP/`grad_diag_interval>0` �Զ����� eager�� |
| debug_logging | `false`��Ĭ�Ͻ�������� epoch ��־����Ϊ `true` ʱ����д�� `debug_metrics.jsonl`�� |
| seed / device / output_dir | 42 / cuda / `runs/streaming_chm` |
| data.root / split_manifest / acceleration | `../data` / `splits/split_manifest.json` / 8 |
| calib_lines / sens_smooth_sigma / sens_eps | 16 / 2.0 / 1e-6 |

Ĭ��Ƿ����ģʽΪ `data.sampling_mode: gro_acs`��ÿ֡����λ���뷽��̶��ɼ����� `acs_lines=16` �� ACS���ٴ� ACS �� GRO ��ѡ�о���ѡȡ�����ߡ���Ԥ���ϸ�Ϊ `round(W / acceleration)`��Ĭ�� W=256��R=8 ʱÿ֡ǡΪ 32 ����ACS=16 ������Χ GRO=16 ���������� `{0,1}`��`calib_lines` ����������ͼʹ�õ�����У׼���ڣ�Ĭ�� 16���� gro_acs ģʽҪ���������� `acs_lines`��׼����ѵ��Ԥȡ����顢��������������ȡͬһ���á�

�� `data.sampling_mode` ��Ϊ `gro` ������־ɵĴ� GRO �����߼���`configs/ablation/` ���������� YAML ��ʽ������ģʽ���Ա���ʷ����ɱȡ�ACS-GRO ֻ�õ�ǰ֡ʵ�ʹ۲⵽�� k-space ����������ͼ����������� k-space ����δ�������ݡ���������ֱ𱨸�ʵ���ܼ����ʡ�ÿ֡����������ACS �����ʺ���Χ��������������ǰ���������λ�ڲֿ��� `./data`����������ʱ׷�� `--data-root data` ���ɡ�

## 8. ѵ����־������ָ�������

### 8.1 ѵ����־�������־

Ĭ��ÿ�� epoch ���ն�������У����� `metrics.jsonl` д��һ���Ϸ� JSON��JSONL ����ԭʼ��ֵ���ȣ����ն���С��λ��ʽ������

```text
Epoch [002/150] | LR: 8.00e-05 | Time: 146.06s
Train | Loss: 0.114613 | L1: 0.050294 | SSIM-L: 0.367814 | DC: 0.008151
Val   | Loss: 0.099813 | PSNR: 21.682 | SSIM: 0.6803 | NRMSE: 0.4655 | KRes: 4.856e-03
```

- Ĭ�� epoch �ֶΣ�`epoch`��`lr`��`train_l1_loss`��`train_ssim_loss`��`train_dc_loss`��`train_total_loss`��`val_total_loss`��`val_psnr`��`val_ssim`��`val_nrmse`��`val_kspace_residual`��`epoch_seconds`��PSNR ���� 3 λС����SSIM/NRMSE ���� 4 λС����Loss ���� 6 λС����LR �� k-space residual ʹ�ÿ�ѧ��������
- �̶������ݻ��֡�ģ�͡��Ż�����scheduler ����ʧ����ֻ��ѵ����ʼʱ���һ�Σ������µ���� PSNR/SSIM checkpoint ʱ�������һ�� `[best]` ��ʾ��`global_step`��`best_psnr`��`best_ssim`��optimizer/scheduler ״̬�� `rng_state` ������������ checkpoint��`metrics` �ֶ�Ϊ�� epoch �ľ����¼����
- �ɰ� `metrics.jsonl` �� `type`��`global_step`��`lr_next`��`train_frames`��`train_volumes`��`train_kspace_residual`���ݶ�ͳ�ơ�`gate_alpha`��`scheduler`��`best_psnr`��`best_ssim`��`val_mag_l1*`��`val_l1_loss`��`val_ssim_loss`��`val_dc_loss` ���� volume/�� Cascade ��ϸ����Ĭ�������`log_every`/`log_volumes` ���ü����Ƴ���������/�� checkpoint �е�����������У��ʱ�����ԣ��Ա�֤ resume ���ݣ���
- `trainer.debug_logging`��Ĭ�� `false`�������������д������ļ� `debug_metrics.jsonl`��ÿ epoch һ�����ֶ�Ϊ `epoch`��`global_step`��`train_grad_norm_mean`��`train_grad_norm_max`��`train_grad_clip_scale_mean`��`gate_alpha`��`gate_mean`���� CHM ʱΪ `null`��`gate_alpha` Ϊ `[]`����`lr_next`���� `trainer.grad_diag_interval > 0` ʱ����д�� `shared_grad_norm_image`��`shared_grad_norm_dc`��`train_grad_clip_scale_mean` ���ݶȲü�����ϵ���� epoch ��ֵ��δ�����ü�ʱΪ 1.0�������Ǵ����ü��Ĳ���������
- ������Ϣ��������ն�Ĭ������� `metrics.jsonl`���ر� `debug_logging` ʱ���������ڵ��ԵĶ���ͳ�Ƽ����� GPU ͬ�������ȡ�� Cascade `alpha`��`return_diagnostics`��CUDA Graph ����ۻ�����
- ��ѡ��Ƶ�����������ݶ���ϣ�`trainer.grad_diag_interval > 0` �� `trainer.debug_logging=true` ʱ��ÿ�� N �� optimizer step �ڴ���ʷ֡�Ϸֱ����ͼ����ʧ���� DC Loss �ڹ��� `encoder.*` �����ϵ��ݶȷ�����Ĭ�� 0 �رգ���

### 8.2 ����ָ��

���� `mag_l1`��`PSNR`��`SSIM`��`NRMSE`��`kspace_residual`������������ֵ�Դ桢��֡�ӳ١���̬�ӳ١�ƽ����֡����ʱ�䣻������

- **NMSE**��$\mathrm{NMSE}=\sum(p-g)^2/(\sum g^2+\epsilon)$������ `nrmse` ����Ϊ $\sqrt{\mathrm{NMSE}}$��
- **Gradient MAE**���������ȵ�λ�µ� `0.5*(mean|dx(pred)-dx(gt)| + mean|dy(pred)-dy(gt)|)`��
- **HFEN**��ͳһ LoG �˲�����`kernel_size=15`��`sigma=1.5`��`normalization='zero_mean_l1'`�������ֵ��L1 ��һ������zero padding����ÿ֡ GT ���ֵ��һ������� `||LoG(pred)-LoG(gt)||_2 / (||LoG(gt)||_2 + eps)`���˲���������¼������ JSON �� `metric_definitions.hfen_log_filter` �С�

���� JSON ���� `metrics_first_frame`��ÿ��������֡����`metrics_with_history`��ʵ�ʿ�����ʷ֡����`metrics_no_history`���޿�����ʷ֡��������ܣ�����¼ `history_mode` / `offline_diagnostic`��ÿ volume ��¼ `history_frames`����ʱ�ھ���ɰ�һ�£�eval + inference_mode��Ԥ�Ⱥ����� FIFO��CUDA ʹ�� events��CPU ʹ�� perf_counter����ʱ���� `model.step`���� SENSE/CG/ȫ�� Cascade/CHM/FIFO�������� I/O��mask/sens Ԥ������ָ������뱣�档���Խ׶��ն�Ĭ�Ͻ�����������Լ���һ�л��ܣ�`[summary] mag_l1=... psnr=... ssim=... nrmse=... kspace_residual=... avg_frame_inference_ms=... first_frame_latency_ms=... steady_state_latency_ms=... peak_memory_mb=... num_parameters=...`�������� volume ��ӡ `[eval]` �л����� JSON��`--output` �ļ��Ա����������ܡ�����ָ���� `per_volume` ��ϸ��

### 8.3 �������ģʽ

`evaluate_streaming_chm.py` / `infer_streaming_chm.py` ���� `--history-mode`��

1. `normal`��Ĭ�ϣ�����ʽ��� FIFO ��ʷ���ٷ����ۡ�
2. `bypass_chm`��ͬһ checkpoint ǿ����·���� CHM ע������ʷд�루������ͬȨ���� Encoder/Decoder����
3. `wrong_history`�����߸����գ�ʹ�á����ڵĹ�ȥ��ʷ������������ 1 �������֡��ʹ���ϸ����Ĺ�ȥ֡����ֻ�ڶ��� FIFO ״̬���У���ʹ��δ��֡������Ⱦ��ʽ����״̬��`offline_diagnostic=true`������ʹ�ö��� `--output` �ļ�����

## 9. ��ڡ�������������������

����ԭ�������ڣ�`prepare_streaming_chm.py`��`check_streaming_chm.py`��`train_streaming_chm.py`��`evaluate_streaming_chm.py`��`infer_streaming_chm.py`����

```bash
# Ĭ�������ã�׼��/���/ѵ��/��ѵ/����/����
python prepare_streaming_chm.py --config configs/streaming_chm.yaml
python check_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda
python train_streaming_chm.py --config configs/streaming_chm.yaml --resume runs/streaming_chm/checkpoints/last.pt --device cuda
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --output runs/streaming_chm/test_metrics.json
python infer_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --save-preds runs/streaming_chm/infer_preds --output runs/streaming_chm/infer_metrics.json
# ��ѡ��AMP ѵ�� / ��Ƶ�����ݶ����
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda --set trainer.amp=true
python train_streaming_chm.py --config configs/streaming_chm.yaml --device cuda --set trainer.grad_diag_interval=50
# ��ʷ���ģʽ��ͬһ checkpoint������������ļ���
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --history-mode bypass_chm --output runs/streaming_chm/diag_bypass.json
python evaluate_streaming_chm.py --checkpoint runs/streaming_chm/checkpoints/best_psnr.pt --split test --device cuda --history-mode wrong_history --output runs/streaming_chm/diag_wrong_history.json
```

### 9.1 ����ʵ�� YAML

`configs/ablation/` ��Ϊ 12 ����ֱ�����е����� YAML�����Ŀ¼���� `runs/ablation/` �¸��Զ����������� `exp02_150ep`/`exp03_no_chm_150ep`�����������ù�����ͬ���ݻ��֡�GRO ������/�������ӡ�ѵ��Ԥ�㣨150 epoch��AdamW��lr 3e-4��weight_decay 1e-4��grad_clip 1.0��l1=0.8��ssim=0.2��seed=42��������Э�飺

| ʵ�� | ���� | ˵�� |
|---|---|---|
| A0 | `A0_magnitude_legacy_unet_no_chm_dc0.1.yaml` | magnitude + ԭ [16,24,32,48] U-Net + no CHM + DC=0.1 |
| A1 | `A1_magnitude_legacy_unet_top3_chm_dc0.1.yaml` | magnitude + ԭ U-Net + ԭ Top-3 CHM��scaled dot, fixed_topk, ����ʽ���Ŷȣ�+ DC=0.1 |
| A2 | `A2_complex_legacy_unet_no_chm_dc0.1.yaml` | complex_ri + ԭ U-Net + no CHM + DC=0.1 |
| A3 | `A3_complex_new_unet_no_chm_dc0.1.yaml` | complex_ri + [16,32,64] + no CHM + DC=0.1 |
| A4 | `A4_complex_new_unet_top3_chm_dc0.1.yaml` | complex_ri + [16,32,64] + ԭ Top-3 CHM + DC=0.1 |
| B2 | `B2_complex_new_unet_cosine_top3_dc0.1.yaml` | complex_ri + [16,32,64] + Cosine Top3 + DC=0.1 |
| B3 | `B3_complex_new_unet_adaptive_no_conf_dc0.1.yaml` | complex_ri + [16,32,64] + Adaptive Threshold��`use_match_confidence=false`��+ DC=0.1 |
| B4 | `B4_complex_new_unet_adaptive_conf_dc0.1.yaml` | complex_ri + [16,32,64] + Adaptive Threshold + Match Confidence + DC=0.1 |
| B5 | `B5_b4_first7_chm_dc0.1.yaml` | B4 ��ǰ 7 �� Cascade ʹ�� CHM��`chm_cascade_indices=[0..6]`�� |
| C1 | `C1_b4_dc0.5.yaml` | B4 + DC=0.5 |
| C2 | `C2_b4_dc1.0.yaml` | B4 + DC=1.0��Ĭ�����õ� DC ���֣� |
| C3 | `C3_b4_dc1.0_grad0.05.yaml` | B4 + DC=1.0 + Gradient Loss=0.05 |

```bash
# ÿ�����ڵ����������������ִ�У��������� ./data ׷�� --data-root data��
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

# ͳһ����Э��ʾ����ÿ��ʵ��Ŀ¼�ֱ����ۣ�
python evaluate_streaming_chm.py --checkpoint runs/ablation/B4_complex_new_unet_adaptive_conf_dc0.1/checkpoints/best_psnr.pt --split test --device cuda --output runs/ablation/B4_complex_new_unet_adaptive_conf_dc0.1/test_metrics.json
```

Ҳ��ͨ�� `--set` �����������ã����磺

```bash
python train_streaming_chm.py --device cuda --set model.use_chm=false --set model.image_representation=magnitude --set model.input_channels=1 --set model.output_channels=1 --set model.encoder_channels=[16,24,32,48] --set model.num_pool_layers=3 --output-dir runs/quick_ablation
```

## 10. Checkpoint ����������ʷʵ��˶�

### 10.1 �¾� checkpoint

- ��ǰ checkpoint ��ʽ����Ϊ `streaming_chm_v3`������ `model`��`optimizer`��`scheduler`��`epoch`��`global_step`��`config`��`best_metrics`��`rng_state`��`metrics`��resume У�� model ������ȫһ�²��ϸ���� `state_dict`��֧�ָֻ� epoch/global_step/LR ��������ֵԤ�Ƚ��ȣ��� `global_step/total_updates` ���㣩��
- �� `streaming_chm_v2` checkpoint����ͨ���� U-Net ״̬�ֵ䡢��Ĭ�����ã��뱾�汾����ṹ/�����������ݣ�`load_checkpoint` ����ȷ�׳� `Incompatible checkpoint` ���󣨰��� legacy/v2 ��ʾ������������ģ�ͼ��ݷ�֧����� `exp02_150ep/checkpoints/*` �� `exp03_no_chm_150ep/checkpoints/*` ����Ϊ��ʷ����������������ڱ��汾 resume ��ֱ�����⣻��������������ѵ������ v3 checkpoint��

### 10.2 ����ʵ����� README �Ĳ�һ�����ʵ��Դ��/��־Ϊ׼��

��� `exp02_150ep` �� `exp03_no_chm_150ep` ��ȷ�ϣ�

- **exp02_150ep**�������� schema��`patch_size=8`��`topk=5`��`cg_iterations=3`��`lr=0.001`��`weight_decay=0`��`normalize_for_loss=true`��`chm_heads=4`��`share_encoder/use_state_align/use_fhr/lambda_eps/lambda_init/chm_position` �ȣ�����ǰ `config.py` ����ȷ�ܾ���Щ�ɼ���ѵ����־������ѧϰ���� Cascade `lambda_k`��ĩ������Լ 0.36�C10.12�����ǹ̶� CG 0.1����û�� `gate/alpha`��`SSIM/DC Loss` �ȵ�ǰ��־�ֶΡ������ val PSNR Ϊ **26.3416 dB��epoch 148��**����� val SSIM Ϊ **0.7626��epoch 134��**��ĩ��Ϊ 26.1932 dB / 0.7609��`val_kspace_residual��0.1024`������ README ��д��27.217 dB / 0.7718���޷������� `exp02_150ep/metrics.jsonl` ���֡�
- **�����޸��������**����ǰ���������ݳ��ڶ� GRO �����ϸ��ֵ�� `(mask>0)`�������� `check_streaming_chm.py` ���� `actual_R(total/sampled)=8.0000`���� nominal R=8 һ�£���`exp02` ��־���ڸ��޸�/����ֶΣ�δ��¼ʵ�ʼ����ʣ����ܾ�����־����ʵ�ʼ����ʡ�`exp03` ʹ�õ�ǰ������/��ֵ����Э�顣
- **exp03_no_chm_150ep**����������ʷ�������ڵ�δ����ѵ��Ŀ¼��δ���뱾���ύ�����ɸ�ʽ��`use_chm=false`��`data.root=data`����־��¼�� epoch 93/150��������� 150 �֣������ val PSNR **28.9032 dB��epoch 92��**����� val SSIM **0.7939��epoch 90��**��ĩ�� 28.8771 dB / 0.7924������ CHM���� `gate_mean/gate_std/alpha_mean/alpha_std` Ϊ null��`gate_alpha=[]`��
- �� README �ơ���ʽȫ��ѵ����δ���С�������������ʷ��¼�д������� `exp02`��150 epoch���� `exp03`��93 epoch����¼������� docstring ʾ��д `best.pt`��ʵ�ʱ������ `best_psnr.pt`��`best_ssim.pt`��`last.pt`���� README �Ѱ�ʵ��Դ������־���¡�
- ��ʵ���� `configs/streaming_chm.yaml` ��Ĭ�ϵ�ͨ���������ÿ������� A1���� A0/A2 �ȣ�������������ã�`exp02_150ep/` �����ݻ���δ�������޸Ĵ�����δ���ٵ� `exp03_no_chm_150ep/` δ���뱾���ύ��

## 11. ��Ԫ���ԡ�ð�̲�����ʵ����

���У�

```bash
python -m unittest discover -s tests -v
```

���԰�ְ����� `test_config.py`��`test_model.py`��`test_history.py`��`test_operators.py`��`test_training.py` �� `test_requirements.py`�������о߼����� `tests/_support.py`���� **48 ������**�����Ǹ���˫ͨ����ת/��в��ȡ�magnitude �� complex_ri ǰ��2/3 ���²����������ߴ硢��ǰ֡�� FIFO ����һ���ԡ��������ƶȹ�ʽ����̬��ѡ�� 0/1/2/3/4��ȫ����ֵ�ϸ��ȣ��������ͶӰ�� bias��������Ч��ʷ֡ Router���ֲ���ƥ�䲻Ӱ������λ�á��߽� padding/�㷶����ȫ��Ч masked softmax �� NaN�����Ŷ�/Gate �����ݶȡ��ֿ���Ƿֿ���ֵ���ݶ�һ�¡�FIFO ÿ֡һ��д��/detach/���������и���/����ԡ�CG �̶� 0.1��lambda_dc=1.0 �� Gradient Loss �ݶȡ���֡�˵��˷��򡢲��� Cascade CHM��Ԥ�� schedule �� checkpoint resume��fixed_topk �ع顢SENSE �������ֵ Mask �ع顢HFEN/Gradient MAE/NMSE��������ʷ���ģʽ����֡/����ʷ����ָ�ꡢȫ������ YAML ������һ���Լ��ȡ�GitHub Actions �� Python 3.10 �� 3.11 �� CPU �������иò��Լ���

- **CPU �ϳ�С�ߴ�ð��**��`CUDA_VISIBLE_DEVICES=""`��16��16��3 ֡��2 Cascade��1 CG step��complex_ri �� magnitude ��һ��ǰ��+���򣩣����������Ϊ `(1,3,16,16)`�������ȫ�������ݶ����ޣ���ʱԼ 0.31s��CPU ���·������ 21 ���ֶ������ޡ�
- **CUDA ��ʵ�ߴ����**��448��256��4 ��Ȧ��15 ֡���� volume��δѵ�����Ȩ�ؽ������Դ�/����/������֤���������ؽ���������
  - Ĭ�� B4/C2��1,426,300 ��������`avg_frame_inference_ms��126.6`����֡��64.4ms����̬��131.1ms�������۷�ֵ�Դ��366.06 MB����ģ�� step ��׼��ֵԼ 225 MB��
  - CUDA Graph ��֡ѵ��ʵ�⣨448��256��batch=1������ʧ+����10 Cascade Ĭ�� B4/C2����eager ��֡Լ **335 ms/֡**����ͬ���� 334�C380 ms��CPU �·� 2 �����С kernel ���� GPU �����ʽ�Լ 20�C25%�������� `trainer.compile=true` ����֡ CUDA Graph �����Լ **83 ms/֡**��Լ 4�� ���٣���ѵ���׶� GPU �����ʻ������� 100%���������ݼ� 1 epoch ʵ�⣨124 ѵ�� volume��1796 ֡��15 ��֤ volume�����̶� Top-K������Ӧ��ֵ�׶��л���ͼ�ͷ�/�ز�������֤����ͼ���񣩣�`epoch_seconds=169.06 s`����ǰͬ���þ�ʵ����־Լ 545�C550 s/epoch��Լ 3.2�� ���٣���nvidia-smi 1 s ���� 173 ���㣬ƽ�� GPU ������ **92.5%**����λ�� 100%��146/173 ��������Ϊ 100%��������Ҫ���Խ���������ͼ������֤/����׼����϶������ֵ�ϣ�ͼ��ǰ����ʧ�� eager ��֡һ�£�loss maxdiff=0.0���������ݶȲ����� cuDNN/TF32 �����ظ����������������ڣ���֡Լ 1e-5��eager �ظ����б���Լ 6e-6������ʵ��Ĭ�����á�magnitude + legacy U-Net��A1������ CHM��A3����ͼ�����Լ���ʵ�ߴ��µ�ͼ�ڶϵ���ѵ��resume �� epoch 2����
  - ��֤/����/����ǰ�� CUDA Graph ʵ�⣨Ĭ�� 10 Cascade��448��256������֤��֡ `avg_frame_inference_ms` �� eager Լ **99.98 ms** ���� **29.58 ms**��ȫ����ָ֤��/��ʧ�� eager ��ȫһ�£�maxdiff=0.0����`evaluate_streaming_chm.py` �� `normal` / `bypass_chm` / `wrong_history` ����ģʽ����ʵ�����ϱ����Ԥ������� eager ����Ԫ��һ�£�maxdiff=0.0����3 Cascade ���ٲ����е�֡Լ 24.6��9.0 ms�����Ѻ˶�����ģʽ���������ͬ�����Դ淽�棺������֡ѵ��ͼ����ʱ `max_memory_allocated��4.7 GB`��Ԥ��Լ 4.8 GB��ͬ�׶�������״/�����׶�ͼԼ 9.6 GB Ԥ�����л��׶��ͷž�ͼ���Զ����գ�9.58��4.90 GB����ȫ���� 24 GB RTX 4090 ����֤ͨ����
  - ����׼�����٣���̨�߳�Ԥȡ HDF5 ��ȡ��Լ 0.38 s/volume��+ ACS-GRO ��������+ pinned �첽�������� GPU ѵ���ص���`estimate_sens_from_kspace` ��Ĭ·�����ټ��㲢���� ACS ������ͳ�ƣ�SSIM ���Ⱥ˻������������ڼ���������������
  - ͬ�ܹ��� CHM A3��969,300 ��������`avg_frame_inference_ms��61.6`����֡��65.2ms����̬��61.3ms�������۷�ֵ�Դ��359.03 MB��
  - ��֡ѵ��ǰ��+����ʵ���ֵ�Դ棨448��256��batch=1��chunk=512����Լ **4.32 GB**��chunk=128/512/null �� autograd ��ֵ�ӽ����ֿ���Ҫ����ǰ����ʱ��ֵ�������ݶ�һ�£���
  - ������������ʵ�⣩��A0=1,128,298��A1=1,386,578��A2=1,128,628��A3=969,300��A4=1,426,300��B4=1,426,300��B5=1,289,200��C2=1,426,300���� exp03 ��¼���� CHM ������Ϊ 686,954���ɼܹ��������ۼ�¼ƽ�� 58.0ms/��ֵ 705.5MB����ʷ�������ʵ���뱾�β���ȫ��ͬ�������������գ���Ĭ�� B4 ���Ӳ����� CHM ���㣬�Դ�/��ʱ�仯�Ա���ʵ��Ϊ׼��δ�������� 150 epoch ѵ�������鹹�ؽ�ָ�꣩��
- ����δ��װ `scipy/skimage`��HFEN ʹ����ʵ�ֵ�ͳһ LoG conv �ˣ������Ѽ�¼�����������ⲿ������
- **ʵ�����������**���ϱ��еĲ�����Ϊ�����ù��쾫ȷ������ʵ�⣩��������ʱ/�Դ�ʵ�⸲��Ĭ�� B4/C2��������ָ����㣩�� A3���� CHM������֡ѵ����ֵ�Դ�ʵ�⸲��Ĭ�� B4/C2��448��256��batch=1��chunk=512��������δ�������ã�A0/A1/A2/A4/B2/B3/B5/C1/C3 �ȣ����Դ���ɰ�����������Ч CHM ������ 1/4 �ֱ��� Bottleneck �����ģ���㣬δ��һʵ�⣻����δ����ʵ���鹹�ؽ�ָ����ʱ��

## 12. �Ƽ�ʵ������˳��

1. ������ A0/A3/A2/A4 ��֤������ʾ��U-Net ���/ͨ����� Top-3 CHM ��Ӱ�죨����ȷ���� U-Net �� complex_ri �Ƿ���ƽṹ/��Ƶϸ�ڣ���
2. ���� B2 ���� cosine ���ƶ���̶� Top-3�������� B3������Ӧ��ֵ����ʽ���Ŷȣ��� B4������Ӧ��ֵ + ��ʽ���Ŷȣ����ֱ���붯̬��ѡѡ����ƥ�����ŶȵĹ��ס�
3. ���� B5 ����ֻ��ǰ 7 ��ע�� CHM �Ƿ���ٺ��ڹ�ƽ��/������Ƶ���֡�
4. ���� C1��C2��C3 ɨ�� DC Loss Ȩ�أ�0.5/1.0���� Gradient Loss��0.05�����۲� PSNR/SSIM/HFEN/Gradient MAE �� `zero_match_ratio`��`similarity_mean`��`match_confidence_mean`��`history_injection_ratio` ��ѵ��ͳ�ƣ�ÿ��ʹ��ͬһ��ѵ��Ԥ��/����/���ݻ�����ͳһ����Э�飬ʹ�� `normal` ��ʷģʽ����ʽ���ۣ��������� `bypass_chm`��`wrong_history` ��������϶��ա�

## 13. �ο�����

- [Learning Truncated Causal History Model for Video Restoration, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/309fd617a4168d592e543690fbd094db-Paper-Conference.pdf)
- [TURTLE �ٷ�ʵ��](https://github.com/Ascend-Research/Turtle)
- [CineVN �ٷ�ʵ��](https://github.com/marcvornehm/CineVN)
