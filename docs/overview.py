"""Rebuild the cross-benchmark table and figure from published summaries."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "experiments"
METHODS = ["sgHMC", "SGLD", "pSGLD", "Dropout", "EKI"]
COLUMNS = ["benchmark", "method", "relL2", "extrap_relL2", "PICP90", "UQ_seconds", "prediction_seconds"]


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def overview():
    poly = {r["method"]: r for r in load(EX / "poly_sghmc_review/tables/summary.csv")}
    bk = {(r["method"], r["domain"]): r for r in load(EX / "burgers_kdv/report/summary.csv")}
    for name in METHODS:
        r = poly[name]
        yield ["Poly", name, r["all_rel"], r["extrap_rel"], r["all_picp90"], r["fit_s"], r["prediction_s"]]
    for name in METHODS:
        r = bk[name, "all"]
        yield ["Burgers-KdV", name, r["relL2"], bk[name, "outside"]["relL2"],
               r["coverage90"], r["UQ_seconds"], r["predict_seconds"]]


def plot(rows):
    import os
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt, font_manager as fm
    font = os.environ["CJK_FONT"]
    fm.fontManager.addfont(font)
    navy, muted, accent = "#162e44", "#50687b", "#00796e"
    mpl.rcParams.update({"font.family": fm.FontProperties(fname=font).get_name(),
                         "font.size": 11, "text.color": navy, "xtick.color": muted,
                         "ytick.color": navy, "pdf.fonttype": 42})
    fig, axs = plt.subplots(2, 4, figsize=(14, 7.9))
    fig.subplots_adjust(left=.12, right=.974, top=.765, bottom=.138, wspace=.17, hspace=.74)
    fig.text(.037, .925, "五种方法的预测误差、区间覆盖与计算代价", fontsize=21, weight="bold")
    fig.text(.037, .872, "四次重复的均值    /    误差和时间越小越好    /    橙色虚线为名义覆盖率 90%", color=muted, fontsize=12)
    for i, (name, desc) in enumerate([("Poly", "50 个测试初值  ·  汇总范数比  ·  外推 t > 0.011"),
                                       ("Burgers–KdV", "9 组参数 × 100 个测试初值  ·  逐轨迹相对误差均值  ·  外推 t > 0.5")]):
        y = [.825, .433][i]
        fig.text(.037, y, name, fontsize=15, weight="bold", color=accent)
        fig.text(.175, y, desc, fontsize=11, color=muted)
        titles = ["全域相对 L²  (%)", "外推相对 L²  (%)", "全域覆盖率  (%)", "新增计算时间  (s)"]
        for j, ax in enumerate(axs[i]):
            vals = [float(r[j+2]) * (100 if j < 3 else 1) for r in rows[5*i:5*i+5]]
            end = [[5, 6, 100, 25], [8, 12, 100, 3.5]][i][j]
            ax.set(xlim=(0, 1.28*end), ylim=(4.55, -.55))
            ax.set_xticks([0, end/2, end], labels=["0", f"{end/2:g}", f"{end:g}"])
            ax.set_yticks(range(5), labels=["sgHMC", "SGLD", "pSGLD", "MC Dropout", "EKI"] if j == 0 else [])
            if j == 0:
                ax.get_yticklabels()[0].set_color(accent)
                ax.get_yticklabels()[0].set_weight("bold")
            ax.set_title(titles[j], loc="left", pad=9, fontsize=12, color=navy)
            ax.tick_params(length=0, pad=6)
            ax.tick_params(axis="x", labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dfe6eb", linewidth=.8)
            if j == 2:
                ax.axvline(90, ls="--", color="#cb602d", lw=1.5, zorder=2)
            for k, val in enumerate(vals):
                c = accent if k == 0 else "#829db4"
                ax.hlines(k, 0, val, lw=3, color=c, zorder=1)
                ax.scatter(val, k, s=42, color=c, zorder=3, clip_on=False)
                x = val + end*.046
                if j == 2 and abs(val-90) < 12:
                    x = max(x, 94)
                ax.text(x, k, f"{val:.3f}" if j == 3 else f"{val:.2f}",
                        va="center", fontsize=10, color=accent if k == 0 else navy)
    fig.text(.037, .032, "新增时间不含公共训练和预测。Poly 按一次方法运行计时，Burgers–KdV 按单个参数组计时。各行坐标范围独立。", fontsize=11, color=muted)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / ("overview." + ext), facecolor="white", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    rows = list(overview())
    with (HERE / "overview.csv").open("w", newline="", encoding="utf-8") as fp:
        csv.writer(fp, lineterminator="\n").writerows([COLUMNS, *rows])
    plot(rows)
