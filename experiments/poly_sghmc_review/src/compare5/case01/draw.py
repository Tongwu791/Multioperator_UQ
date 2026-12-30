import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import os

from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from PIL import Image

if os.environ.get("CJK_FONT"):
    fm.fontManager.addfont(os.environ["CJK_FONT"])
fm.findfont("Noto Sans CJK SC", fallback_to_default=False)
mpl.rcParams.update(
    {
        "font.family": ["DejaVu Sans", "Noto Sans CJK SC"],
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.unicode_minus": False,
        "font.size": 11,
        "lines.solid_capstyle": "round",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
c = "#192f43"
muted = "#486276"
gray = "#cdd9df"
shade = "#eff5f8"
d = np.genfromtxt("case01.csv", delimiter=",", names=True)
t = d["t"]
names = ["sgHMC", "SGLD", "pSGLD", "Dropout", "EKI"]
lab = ["sgHMC", "SGLD", "pSGLD", "MC Dropout", "EKI"]
colors = ["#006c65", "#305fbd", "#8745aa", "#c2591e", "#8a6713"]
E, U = [np.array([d[k + s] for k in names]) for s in ("_RMSE", "_RMS_SD")]
print("endpoint", E[:, -1], U[:, -1])


def save(fig, file):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(file + "." + ext, dpi=300, facecolor="white")
    a = Image.open(file + ".png").convert("RGB")
    a.thumbnail((1380, 1000))
    a.save(file + "_preview.png", optimize=True)


def base(ax, upper, yticks):
    ax.axvspan(0.01, 0.02, color=shade, zorder=0)
    ax.axvline(0.01, color="#7d98a6", lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set(
        xlim=(0, 0.02),
        ylim=(0, upper),
        xticks=[0, 0.005, 0.01, 0.015, 0.02],
        yticks=yticks,
    )
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if v == 0 else "%.3f" % v)
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if v == 0 else "%.2f" % v)
    )
    ax.tick_params(colors=muted, length=0, pad=7)
    ax.grid(axis="y", color="#dfe7eb", lw=0.7)
    ax.spines[["left", "bottom"]].set_color(gray)


def linelegend(fig, x, y):
    fig.legend(
        [
            Line2D([], [], lw=2.3, color=c),
            Line2D([], [], color=c, lw=2.3, ls=(0, (4, 2.5))),
        ],
        ["真实误差  RMSE", "预测不确定性  RMS(σ)"],
        frameon=False,
        ncol=2,
        loc="center left",
        bbox_to_anchor=(x, y),
        borderaxespad=0,
        handlelength=2.8,
        fontsize=11,
        labelcolor=c,
    )


fig = plt.figure(figsize=(13.5, 8.1))
fig.text(0.067, 0.94, "各方法的真实误差与预测不确定性", fontsize=20, color=c)
linelegend(fig, 0.618, 0.947)
fig.text(
    0.068,
    0.88,
    "测试初值 01   /   161 个空间点   /   4 次重复的平均值   /   浅色区域为时间外推段（t > 0.010）",
    color=muted,
)
for j in range(5):
    ax = fig.add_axes([0.068 + 0.316 * (j % 3), 0.548 - 0.393 * (j // 3), 0.266, 0.248])
    base(
        ax,
        0.335 if j == 3 else 0.102,
        [0, 0.10, 0.20, 0.30] if j == 3 else [0, 0.025, 0.05, 0.075, 0.10],
    )
    if j != 3:
        ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.tick_params(labelsize=9.5)
    ax.set_title(lab[j], loc="left", fontsize=13, weight="bold", pad=9, color=c)
    if j == 3:
        ax.set_title("纵轴单独缩放", loc="right", pad=9, color=muted, fontsize=9.5)
    if j in [0, 3]:
        ax.set_ylabel("空间均方根", labelpad=7, color=c)
    ax.set_xlabel("时间  t", labelpad=5, color=c)
    ax.plot(t, E[j], color="#184867", lw=2.25)
    ax.plot(t, U[j], color="#c45c1a", ls=(0, (4, 2)), lw=2.25)
for h, col in zip(fig.legends[0].legend_handles, ["#184867", "#c45c1a"]):
    h.set_color(col)
ax = fig.add_axes([0.698, 0.135, 0.268, 0.30])
ax.axis("off")
ax.text(0, 1, "末时刻比较   t = 0.020", color=c, weight="bold", fontsize=12)
for x, s in [(0, "方法"), (0.63, "真实误差"), (1, "不确定性")]:
    ax.text(x, 0.84, s, color=muted, ha="left" if x == 0 else "right", fontsize=10)
for j in range(5):
    y = 0.69 - j * 0.143
    ax.axhline(y + 0.095, color=gray, lw=0.7)
    ax.text(0, y, lab[j], fontsize=11, color=c, va="center")
    ax.text(0.63, y, "%.5f" % E[j, -1], ha="right", color="#184867", va="center")
    ax.text(1, y, "%.5f" % U[j, -1], ha="right", color="#b94d14", va="center")
fig.text(
    0.067,
    0.038,
    "真实误差按预测均值与数值参考解之差计算。不确定性按各空间点的预测标准差计算。两者均取空间均方根。",
    color=muted,
    fontsize=10,
)
save(fig, "case01_panels")
