# Burgers–KdV 实验复现

[五方法基准](report/README.md) · [相对噪声](noise/report/README.md) · [采样降权](abs_noise/report/README.md) · [匹配高斯似然](sigma_fit/report/README.md) · [总览](../../README.md)

## 入口和依赖

报告中的 CSV 和 PDF 可直接使用。复核发布表格可在仓库根目录执行 `python verify.py`。各噪声目录内的同名脚本还要读取模型输出和测试场，供重新计算时使用。

全流程使用 Linux、Python 3.11、JAX 0.4.30、CUDA 12、cuDNN 9 和两张可用的 GPU，原测为 H100 80GB。两个工作进程分别使用设备 0 和 1。请在独立 Python 环境中进入本目录，确认可用设备后启动。环境变量 CJK_FONT 需指向本机的中文字体文件。

~~~bash
python -m pip install -r requirements.txt
python -c 'import jax; print(jax.devices())'
export CJK_FONT=/path/to/NotoSansCJKsc-Regular.otf
bash reproduce.sh
~~~

[执行脚本](reproduce.sh) 在本目录创建全新的 `runs/replay.*`，四个阶段均在这一工作区中生成数据、权重、预测场及报告图表。启动时会显示完整路径。请保留足够空间，运行中不要移动工作目录，后续阶段用符号链接共享输入。原始 Markdown 是对本次已完成结果的解读，重跑时应按新生成的表格解读。首次编译、硬件差异和浮点顺序均可能影响计时和轨迹。

## 计算顺序

1. [generate.py](generate.py) 从种子 20261230 生成独立初值和九组方程参考解，训练与测试互斥。缺失的 Burger.mat 不参与流程。对照原求解器并做步长减半检查。[历史输入校验和](input_hashes.txt) 记录上次运行的数据、教师和九个学生文件，重新训练的二进制文件可能有差异。
2. [teacher.py](teacher.py) 训练教师。[base.py](base.py) 实现残差与三阶导数。[student.py](student.py) 训练九个学生。[uq.py](uq.py) 完成五方法比较。[summarize.py](summarize.py) 与 [plots.py](plots.py) 生成基准统计与图件。
3. [noise](noise/report/README.md) 以训练标签 RMS 为单位叠加噪声。每档重新训练，共用干净测试集。sgHMC 配对比较固定与变化温度。
4. [abs_noise](abs_noise/report/README.md) 改用绝对标准差并生成三组标签，按原损失重训。用干净模型的训练残差估计尺度下限，检查各项梯度并对照后验降权。
5. [sigma_fit](sigma_fit/report/README.md) 复用上述完全相同的含噪训练数据和重新估计的尺度。在 [likelihood.py](sigma_fit/likelihood.py) 中定义观测项，由教师、学生和采样器共用。n0、n1、n3、n5 为匹配组，f3、f5 为同标签固定似然 σ = 0.01 的对照。核对梯度和预测后生成新观测、配对区间及跨轮次表。

## 来源和验证范围

[snapshot](snapshot) 只包含[上游固定版本](https://github.com/Tongwu791/Generative-Burgers-KdV/tree/830e79c4edfa9a3620c66b663f2f52bec8c2c3ba)的三个依赖文件。入口从 eval_teacher_extrap.py 和 ablation_variants.py 提取所用定义，跳过上游训练入口和未用的 PyTorch 数据加载器。gen_extrap_refs.py 用于参考解比对。

本次归档使用保留的预测场重新计算了五方法六份基准 CSV，和归档前的统计一致。三轮噪声均执行了对应的验证程序，包含最高噪声的直接预测复核。主实验核对了观测目标及梯度，并对教师、学生的匹配与固定组分别检查干净解和新观测覆盖率。本次整理没有完整重跑双卡训练。
