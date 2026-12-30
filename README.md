# Multioperator_UQ

**神经算子的全参数不确定性量化** · Poly 反应扩散与 Burgers–KdV 方程

[HMC 与 sgHMC 如何处理梯度](docs/HMC_vs_sgHMC.md) · [五方法总表](docs/overview.csv) · [比较图 PDF](docs/overview.pdf) · [高斯观测似然实验](experiments/burgers_kdv/sigma_fit/report/README.md)

本仓库以 sgHMC 为主方法，比较 SGLD、pSGLD、MC Dropout 和 EKI。两个算例都先训练教师与学生，再评估学生预测的精度、区间覆盖和计算代价。全参数指每个学生网络中所有可训练的分支与主干参数，方程特征网络保持冻结。

## 1　预测更准时，区间也更可靠吗

在本次五种 UQ 配置中，**sgHMC 的全域与外推相对 L² 在两个算例中均最低，区间覆盖表现却随算例变化**。在 Poly 上，名义 90% 区间的全域覆盖率为 94.67%，外推达到 98.58%。在 Burgers–KdV 上，全域仅覆盖 81.79%，低黏性组更容易低估误差。单独追求高覆盖率会鼓励过宽区间，应同时考察宽度和区间评分。

![两组实验的精度、覆盖与增量时间](docs/overview.png)

| 算例与方法 | 全域相对 L² | 外推相对 L² | 全域 PICP90 | 新增时间 / 秒 | 预测 / 毫秒 |
|---|---:|---:|---:|---:|---:|
| Poly · **sgHMC** | **1.753%** | **2.200%** | 94.67% | 20.823 | 97.02 |
| Poly · SGLD | 2.264% | 2.892% | 90.08% | 19.739 | 98.02 |
| Poly · pSGLD | 2.476% | 3.168% | 81.09% | 19.768 | 99.38 |
| Poly · MC Dropout | 3.699% | 4.490% | 92.02% | 15.207 | 99.29 |
| Poly · EKI | 4.307% | 5.130% | 8.67% | 1.284 | 97.99 |
| Burgers–KdV · **sgHMC** | **5.199%** | **8.198%** | 81.79% | 2.945 | 11.23 |
| Burgers–KdV · SGLD | 6.134% | 9.978% | 59.58% | 2.940 | 11.26 |
| Burgers–KdV · pSGLD | 6.686% | 11.006% | 44.07% | 2.947 | 11.24 |
| Burgers–KdV · MC Dropout | 7.336% | 11.456% | 98.86% | 2.916 | 11.29 |
| Burgers–KdV · EKI | 5.817% | 9.587% | 0.44% | 0.239 | 11.22 |

- **Poly** 用 50 个独立测试初值，按所有时空点和初值汇总范数。教师标签到 0.01，外推统计取 (0.011, 0.02]，保留过渡带。确定性学生全域误差为 2.292%。[实验与消融](experiments/poly_sghmc_review/README.md) · [四次重复](experiments/poly_sghmc_review/tables/trials.csv) · [单例时间分面 PDF](experiments/poly_sghmc_review/figures/case01_panels.pdf)
- **Burgers–KdV** 用 9 组方程参数和共用的 100 个测试初值，对 900 条轨迹的相对误差取平均。监督到 0.5，外推为 (0.5, 2]。确定性学生全域误差为 5.04%，略低于 sgHMC。sgHMC 的 90% 区间评分为 0.02801，在本组五种方法中最低。[实验与校准分析](experiments/burgers_kdv/report/README.md) · [逐次结果](experiments/burgers_kdv/report/by_run.csv) · [单例时间分面 PDF](experiments/burgers_kdv/report/case01_panels.pdf)
- **统计口径**。每种方法在同一训练终点上重复四次，每次 160 个函数样本。PICP90 为参考解落在均值 ± 1.645 倍标准差内的网格点占比。新增时间排除公共训练、首次编译与预测。Poly 按单次运行统计，Burgers–KdV 按单个参数组统计。两套计算实现和预测网格不同，只在同一算例内比较代价。

## 2　sgHMC 怎样处理小批次梯度

经典 HMC 使用确定的全量梯度构造轨迹，在末端根据完整能量作接受校正。sgHMC 在轨迹中更换小批次，摩擦帮助耗散梯度误差带来的额外动能，人工扰动用于补足目标扩散。这里使用固定标量修正、固定步长及梯度裁剪，没有全量接受步骤。**本次没有实测全批 HMC。** [方法推导、代码对应与限制](docs/HMC_vs_sgHMC.md)

Poly 将蒸馏数据的平均损失乘以 250 × 41 × 18 = 184,500。与乘 1 的配对组相比，两组各有 9,600 步全部触发范数裁剪，整体倍率在归一化后抵消。进一步移除似然梯度、保留相同先验与随机数，外推 RMSE 从 0.02568 升至 0.19148。**这里起关键作用的是梯度方向。** [缩放 A/B](experiments/poly_sghmc_review/figures/paired_comparison.png) · [移除似然梯度](experiments/poly_sghmc_review/figures/prior_ablation.png)

## 3　训练标签加噪后，模型不确定性如何变化

训练标签的高斯噪声分级实验在 Burgers–KdV 上完成。Poly 保留梯度和随机扰动的配对消融，未进行同样的标签噪声扫描。

| 实验 | 控制方式 | 主要观察 |
|---|---|---|
| [相对噪声与温度](experiments/burgers_kdv/noise/report/README.md) | 训练标签 RMS 的 0%、1%、5%、10%，同权重比较固定与放缩温度 | 5% 档全域覆盖从 79.17% 升至 89.39%。10% 档区间加宽至 2.63 倍，评分从 0.02933 变为 0.03614，表现变差。 |
| [绝对噪声与采样降权](experiments/burgers_kdv/abs_noise/report/README.md) | σ 取 0、0.01、0.03、0.05，按原目标重训，仅在采样阶段调整监督权重 | 学生监督域模型标准差仅变化 −0.5%。起点处含噪监督梯度与联合梯度的范数比中位数仅 0.055%。 |
| [高斯似然匹配，主实验](experiments/burgers_kdv/sigma_fit/report/README.md) | 复用绝对噪声标签，教师和学生在训练与采样中都使用相应 σ，固定 T = 0.01 | 教师、学生监督域 RMSE 和模型标准差随噪声逐档增大。另在相同训练标签上对照固定似然 σ = 0.01。 |

### 主实验的监督时段 [0, 0.5]

| 真实 σ | 教师 RMSE | 教师模型标准差 | 学生 RMSE | 学生模型标准差 | 学生干净解 PICP90 | 学生外推相对 L² |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.003536 | 0.002097 | 0.004021 | 0.001374 | 70.76% | 14.37% |
| 0.01 | 0.003727 | 0.002372 | 0.004420 | 0.001674 | 73.89% | 9.13% |
| 0.03 | 0.004546 | 0.003571 | 0.005067 | 0.002245 | 76.81% | 9.11% |
| 0.05 | 0.006061 | 0.004568 | 0.006028 | 0.002343 | 71.52% | 9.69% |

模型标准差取逐点标准差的均方根。无噪声组使用干净训练残差设定似然下限，与原五方法实验的训练目标不同。物理约束覆盖全时域，外推域没有人为添加观测方差。共享参数仍会传递训练数据变化，不能据此推断加噪普遍有利于外推。

**同标签配对更能说明 σ 的作用。** 固定真实训练噪声为 0.05，将似然 σ 从 0.01 改为 0.05 并从教师起重训。学生监督域干净解覆盖率从 56.53% 升至 71.52%，配对差为 +15.00 个百分点，按初值重抽的 95% 区间为 [14.25, 15.72] 个百分点。RMSE 从 0.00546 升至 0.00603，区间评分从 0.02588 降至 0.02246，外推相对 L² 从 11.59% 降至 9.69%。

![同一批训练标签下，匹配与固定似然标准差的对照](experiments/burgers_kdv/sigma_fit/report/sigma_control.png)

加上独立测量方差后，匹配组对 (0, 0.5] 内未来含噪观测的覆盖达到 89.80%。干净解覆盖仍为 71.52%，两种任务的校准结论应分开报告。[时间分面 PDF](experiments/burgers_kdv/sigma_fit/report/time_grid.pdf) · [新观测 PDF](experiments/burgers_kdv/sigma_fit/report/observations.pdf) · [配对统计](experiments/burgers_kdv/sigma_fit/report/paired_delta.csv)

## 4　复核与复现

仓库根目录执行 `python verify.py`，仅需 Python 3.11 标准库。脚本从逐次记录复核汇总表和配对差，检查图表、链接及文件完整性。使用 Matplotlib 和中文字体时，可设置 `CJK_FONT` 为 Noto Sans CJK SC 的 OTF 绝对路径，再运行 `python docs/overview.py` 生成总图和总表。

| 算例 | 复跑入口 | 代码来源 |
|---|---|---|
| Poly | [权重校验与独立数据生成](experiments/poly_sghmc_review/README.md) | [Multioperator-sgHMC · ed0ced4](https://github.com/Tongwu791/Multioperator-sgHMC/tree/ed0ced46155ca2ad27084b1eafc35f1e1395c122) |
| Burgers–KdV | [数据生成、双卡训练与三轮噪声对照](experiments/burgers_kdv/README.md) | [Generative-Burgers-KdV · 830e79c](https://github.com/Tongwu791/Generative-Burgers-KdV/tree/830e79c4edfa9a3620c66b663f2f52bec8c2c3ba) |

两个源仓库均缺少本次所需的原始测试矩阵。本仓库使用按相应方程独立生成的数据，无法逐样本复核原作者数据。保留代码、统计表与图件，不分发原始矩阵、权重和完整参数链。每档仅一套训练和一份噪声场，四次采样反映条件于训练结果的波动。持续裁剪及链混合诊断限制了严格后验解释。
