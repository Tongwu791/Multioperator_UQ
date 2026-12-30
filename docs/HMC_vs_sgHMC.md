# 从 HMC 到 sgHMC，怎样处理小批次梯度

[实验总览](../README.md) · [Poly 梯度对照](../experiments/poly_sghmc_review/README.md) · [Burgers–KdV 观测似然](../experiments/burgers_kdv/sigma_fit/report/README.md)

**核心区别在于梯度误差如何进入动力学。** 标准 HMC 在一条轨迹上使用确定的全数据势能梯度，末端用完整能量作接受校正。sgHMC 允许每步只看一小批数据，用摩擦耗散随机梯度带来的额外动能，再按目标扩散强度补充随机扰动。这里的 HMC 用于说明算法原理。两组 PDE 实验均未实测全批 HMC，无法据此报告相对 HMC 的加速比或精度差。

## 1　标准 HMC 的基准

设目标为 $\pi_T(\theta)\propto\exp[-U(\theta)/T]$，其中 $U$ 包含负对数似然和负对数先验。标准贝叶斯目标通常取 $T=1$。引入质量矩阵 $M$ 和动量 $r$，定义

$$
H(\theta,r)=U(\theta)+\tfrac12 r^\mathsf{T} M^{-1}r,\qquad
\dot\theta=M^{-1}r,\quad \dot r=-\nabla U(\theta).
$$

从 $\mathcal N(0,TM)$ 刷新动量，以步长 $h$ 做若干次蛙跳积分。一个积分步依次更新

$$
r_{1/2}=r-\tfrac h2\nabla U(\theta),\qquad
\theta'=\theta+hM^{-1}r_{1/2},\qquad
r'=r_{1/2}-\tfrac h2\nabla U(\theta').
$$

标准蛙跳积分具有可逆性和保体积性。配合动量翻转，用 $\min(1,\exp[-(H'-H)/T])$ 作 Metropolis 接受校正，拒绝时保留原位置。完整势能的计算也要访问全部数据。该校正可处理积分离散误差，有限链仍需检查混合。

## 2　直接把全梯度换成 SGD 梯度会怎样

当 $U=U_0+\sum_{i=1}^{N}\ell_i$，等概率抽取大小为 $b$ 的批次 $B$，常用估计为

$$
\widehat g_B=\nabla U_0+\frac{N}{b}\sum_{i\in B}\nabla\ell_i
=\nabla U+\varepsilon_B,\quad
\mathbb E[\varepsilon_B\mid\theta]=0,\quad
\operatorname{Cov}[\varepsilon_B\mid\theta]=\Sigma_B(\theta).
$$

这个无偏关系针对未裁剪、正确加权的可加损失。若每类数据各自求和，需要分别按其样本量缩放。小批次 RMSE 的平方根和后续范数裁剪都会改变这个关系。

考虑一步动量更新，梯度误差额外引入 $-h\varepsilon_B$。给定当前状态且新批次独立时，其协方差为 $h^2\Sigma_B$。对比使用全梯度的同一步，平均多出的动能为

$$
\mathbb E[\Delta K_{\rm extra}\mid\theta,r]
=\frac{h^2}{2}\operatorname{tr}(M^{-1}\Sigma_B)\ge 0.
$$

即使梯度估计无偏，误差在动能二次项中依然有贡献。优化中的 SGD 关注损失下降，采样还要保持正确的分布。逐步独立换批次时，通常无法直接沿用标准 HMC 的确定性轨迹论证。用随机小批次能量代替接受率中的全能量也没有一般的精确性保证。

## 3　sgHMC 的摩擦与噪声补偿

以全梯度的欠阻尼 Langevin 方程为参照，取常数对称正定摩擦矩阵 $C$。

$$
d\theta=M^{-1}r\,dt,\qquad
dr=-\nabla U\,dt-CM^{-1}r\,dt+\sqrt{2TC}\,dW_t.
$$

在适当的正则性条件下，该连续过程保持 $\exp(-H/T)$ 对应的联合分布。若用小批次梯度做一步 Euler 动量更新，并假设梯度误差与人工噪声独立，按协方差匹配可写出

$$
\underbrace{h^2\Sigma_B}_{\text{batch}}+
\underbrace{Q_{\rm inject}}_{\text{added}}
\ \approx\ 2hTC,\qquad Q_{\rm inject}=2hTC-h^2\widehat\Sigma_B.
$$

当 $T=1$ 时，文献常记 $\widehat B=h\widehat\Sigma_B/2$，于是补充噪声协方差为 $2h(C-\widehat B)$。必须保证协方差半正定。减小步长、增大批量或调整摩擦可改变这一条件。协方差估计、梯度相关性、非高斯误差与离散步长都会影响结果。上述关系说明补偿原理，下面按仓库实际的速度变量和温度约定写更新。

| 环节 | 标准 HMC | 本实验 sgHMC |
|---|---|---|
| 每步使用的信息 | 全数据确定性梯度 | 随机监督、蒸馏或物理批次 |
| 动量 | 每条轨迹刷新，轨迹内近似守恒 | 每步保留 90%，叠加梯度与高斯扰动 |
| 校正 | 轨迹末端计算完整能量并接受或拒绝 | 无全量接受步骤，采用固定摩擦与标量噪声修正 |
| 主要代价 | 多次全梯度和完整势能 | 多次小批次梯度，仍需检查有效样本数与混合 |
| 误差来源 | 链长、混合、数值稳定性 | 另含梯度近似、裁剪、固定步长、扩散失配 |

## 4　程序实际采样了什么

[Poly 更新](../experiments/poly_sghmc_review/src/compare5/chains.py) · [Burgers–KdV 学生更新](../experiments/burgers_kdv/uq.py) · [含噪教师和学生更新](../experiments/burgers_kdv/sigma_fit/sampling.py)

令 $\theta_\star$ 为训练终点，$L_B$ 为小批次联合损失，$\xi_k\sim\mathcal N(0,I)$。实际速度更新为

$$
g_k=\operatorname{clip}_{300}(N\nabla L_B)+500(\theta_k-\theta_\star),
$$

$$
v_{k+1}=(1-\alpha)v_k-\eta g_k+
\sqrt{2\eta T(\alpha-\eta V/2)}\,\xi_k,\qquad
\theta_{k+1}=\theta_k+v_{k+1}.
$$

- 两组主实验使用 $\eta=2\times10^{-6}$、$\alpha=0.1$、$T=0.01$、$V=0.1$。每个坐标的人工扰动标准差约为 $6.32455\times10^{-5}$。修正项 $\eta V/2=10^{-7}$，仅为摩擦系数的百万分之一。这里温度乘在整个扩散项外部，固定标量 $V$ 没有逐步估计裁剪后的梯度协方差。不能将其解释为测得的观测方差或已精确抵消的梯度噪声。
- 先裁剪联合损失的梯度，再加以训练终点为中心的二次收缩梯度。中心来自同一批数据，具有局部正则化的含义。持续裁剪后的向量场一般未必对应原势能的梯度。
- 各配置使用四个采样种子，每链 2,400 步，舍弃 800 步，间隔 10 步保留 160 个预测函数。按链算指标再平均。抽稀没有保证独立性，四条链也没有覆盖四次独立训练。

### Poly 的 184,500 来自哪里

每个初值有 41 个空间位置和 18 个时刻，250 个初值给出 $250\times41\times18=184\,500$ 行教师标签。[原始目标](../experiments/demo/full_sghmc_demo_poly.py)中的两项方差均取 0.05，物理权重为 0.1，所以

$$
L_B=\frac{\mathrm{MSE}_{KD}}{2(0.05)}+
\frac{0.1\,\mathrm{MSE}_{res}}{2(0.05)}
=10\,\mathrm{MSE}_{KD}+\mathrm{MSE}_{res}.
$$

$N$ 把平均损失放大到蒸馏标签求和的尺度。100,000 个物理配点同样沿用这一乘数，因而整体是加权目标。它会放大裁剪前梯度，不能单独解释裁剪后的行为。

- **缩放 A/B**。乘 184,500 和乘 1 的两组各有 9,600/9,600 步触发裁剪。对任意正数 $c$，只要 $c\|g\|>300$，就有 $\operatorname{clip}_{300}(cg)=300g/\|g\|$。同一点的方向保留而乘数抵消。第一对链用双精度完成缩放、求范数和裁剪后转回单精度，轨迹一致。[配对统计](../experiments/poly_sghmc_review/tables/paired_summary.json)
- **去除似然梯度**。保持相同随机数与收缩项，外推 RMSE 从 0.02568 升至 0.19148，约为原值的 7.46 倍。统一缩放几乎不起作用与梯度方向很重要这两个结论可以同时成立。[移除似然实验](../experiments/poly_sghmc_review/figures/prior_ablation.png)
- **保守性**。Poly 外推的平均预测标准差约 0.06135，RMSE 约 0.02488，90% 区间覆盖 98.58%。这些统计支持该配置的外推区间偏宽。Burgers–KdV 外推覆盖仅 85.03%。两组结果不能把保守性归结为 sgHMC 的必然性质，现有消融也没有单独识别摩擦、温度或裁剪的因果贡献。Poly 参数分链 R̂ 的中位数为 1.114，59.81% 的维度超过 1.1。[混合诊断](../experiments/poly_sghmc_review/tables/diagnostics.json)

### Burgers–KdV 的观测噪声为何另行处理

学生每个参数组 $N=500\times26^2=338\,000$，教师 $N=4\,500\times26^2=3\,042\,000$。在[最新实验](../experiments/burgers_kdv/sigma_fit/likelihood.py)中，正时间观测的二次项系数随假定标准差变化，$\sigma=0.01,0.03,0.05$ 分别对应 $5\,000,555.56,200$。这会改变监督梯度相对于蒸馏、初值与物理梯度的方向和训练终点，统一裁剪无法消除这些变化。无噪声组和初值使用各自的干净训练残差下限。

| 量 | 来源 | 作用 |
|---|---|---|
| 真实训练噪声 $\sigma_{\rm data}$ | 对正时间标签一次性加噪 | 决定训练数据，跨链固定 |
| 似然标准差 $\sigma_{\rm model}$ | 训练和采样假定的误差尺度 | 改变观测项相对权重，可与真实噪声失配 |
| 梯度误差 $\varepsilon_B$ | 随机抽批 | 即使标签完全干净也存在 |
| 人工扰动 $\xi_k$ 与温度 $T$ | 采样器 | 控制参数扩散，作用于共享参数 |
| 模型标准差 $s_f$ | 样本函数的逐点离散度 | 用于与干净参考解比较 |
| 新观测标准差 | $\sqrt{s_f^2+\sigma_{\rm model}^2}$ | 仅用于有独立测量噪声的新观测 |

学生在整个 $[0,2]$ 上使用物理约束，监督仅到 0.5。外推时不额外添加观测方差，但网络权重、初值与教师知识共享，早期噪声仍可向外推传播。各档最新实验都固定 $T=0.01$，便于把这种传播与全局升温区分开。[同标签重训对照](../experiments/burgers_kdv/sigma_fit/report/README.md)

## 参考文献

1. Neal, R. M. (2011). [MCMC Using Hamiltonian Dynamics](https://arxiv.org/abs/1206.1901). Handbook of Markov Chain Monte Carlo, Chapter 5.
2. Chen, T., Fox, E. B. & Guestrin, C. (2014). [Stochastic Gradient Hamiltonian Monte Carlo](https://proceedings.mlr.press/v32/cheni14.html). ICML, PMLR 32(2), 1683–1691.
