#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
================================================================================
 全参数空间 sgHMC demo（poly 版）—— teacher_poly 学生，45,500 维，无 replica
================================================================================

【与 full_sghmc_demo_pi1.py（旧口径）的差异】
  1. Feature 网输入：41 维函数采样 → **(α,β)∈R² 多项式参数**（teacher_poly 设计）；
     PDE：u_t − u_xx + αu² + βu = sin(x)，残差目标由 e^x 改为 **sin(x)**。
  2. 教师：teacher_model_params.pkl → teacher_poly_params.pkl；
     固定 seen 参数 (α,β)=(−1,−1)（网格块 0）。
  3. 数据集：data_Ex.mat → data_test_poly.mat（part1 块 0 的 50 个新初值）。
  4. 噪声底 σ_k²/σ_r²：不写死，在 MAP 处运行时标定（phase2 做法）。
  5. MAP 预热 lr=1e-4（RESULTS_5K_LR4：聚类初始化臂最优）。

【采样器】sgHMC（对应 reSGMCMC 仓库 sgmcmc.py 的 Sampler，去掉 replica）：
    v ← m·v − η·g_mb + σ√T·ξ ；θ ← θ + v
    α = 1−m, β = 0.5·V·η（梯度噪声修正）, σ = √(2η(α−β))，V 在 MAP 处实测。
  小批量似然梯度做 GCAP=300 范数裁剪；收缩先验梯度 λ_c(θ−θ_MAP) 精确保留
  （不裁剪——旧 PI1 版实证：裁掉先验回复力会导致链匀速逃逸）。

【运行】服务器目录（需 teacher_poly_params.pkl 与 data_test_poly.mat）：
  python experiments/demo/full_sghmc_demo_poly.py --gpu 0     （约 1–2 分钟）
================================================================================
"""
import argparse
import os
import pickle
import sys
import time

for _i, _a in enumerate(sys.argv):                 # GPU 选择必须在 import jax 前
    if _a == '--gpu' and _i + 1 < len(sys.argv):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', sys.argv[_i + 1])

import numpy as np
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from jax.flatten_util import ravel_pytree
from sklearn.cluster import KMeans

T0 = time.time()
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT_DIR, exist_ok=True)

# ================================================================== 第 1 部分 =
#        常量：多项式反应族设定（对照 sgld_demo_poly.py / RESULTS_5K_LR4）
# ============================================================================
ALPHA_C, BETA_C = -1.0, -1.0            # seen grid block 0 of {-1,0,1}^2
TAU, T_STUD, L_DOMAIN = 0.01, 0.02, 2.0
M_SENS, K_GRID = 41, 18
NKD_SEEDS, N_RES = 60, 8000
W_RES = 0.1
LAMC = 500.0                             # 收缩先验强度（全参数空间稳定器）
LR_MAP = 1e-4                            # MAP 预热 lr（聚类初始化臂最优）
WARM_STEPS = 1200
BATCH_KD, BATCH_RES = 2048, 1024
GCAP = 300.0                             # 只作用于小批量【似然】梯度
SIGK2 = SIGR2 = None                     # MAP 处运行时标定

# --- sgHMC 超参（对应 sgmcmc.py 的 Sampler） ---
SG_STEPS = 2400
SG_BURN  = 800
SG_THIN  = 10                            # → 160 个样本
MOMENTUM = 0.9                           # m → α = 1 − m = 0.1
ETA0     = 1e-5
TEMP     = 1.0                           # 无回火
V_NSAMPLE = 8
SSE_N = 1.0     # 似然求和缩放因子（reSGMCMC 的 loss*total；1.0=MSE 形式）
VFIX = 0.0      # >0 时人工固定 V（仓库做法），跳过实测
GCAP_OVERRIDE = 0.0  # >0 时绝对覆盖裁剪上限（默认 GCAP·SSE_N 随能量缩放）

# ================================================================== 第 2 部分 =
#       模型定义：teacher_poly（feature 输入 = (α,β)）与 KMeans 压缩学生
# ============================================================================

def MLP(layers, activation=jnp.tanh):
    def init(rng_key):
        def init_layer(key, d_in, d_out):
            glorot = 1.0 / np.sqrt((d_in + d_out) / 2.0)
            return glorot * random.normal(key, (d_in, d_out)), jnp.zeros(d_out)
        key, *keys = random.split(rng_key, len(layers))
        return list(map(init_layer, keys, layers[:-1], layers[1:]))
    def apply(params, inputs):
        for W, b in params[:-1]:
            inputs = activation(jnp.dot(inputs, W) + b)
        W, b = params[-1]
        return jnp.dot(inputs, W) + b
    return init, apply

FE_init, FE = MLP([2, 100, 100, 100, 100, 100, 100, 100])       # feature: (α,β)→100
BR_init, BR = MLP([M_SENS, 100, 100, 100, 100, 100, 100, 100])  # branch: u 传感器
TR_init, TR = MLP([2, 100, 100, 100, 100, 100, 100, 100])       # trunk: (t,x)

def u_init(x, w):
    return (w[0]*jnp.sin(np.pi*x) + w[1]*jnp.sin(2*np.pi*x)
            + w[2]*jnp.sin(4*np.pi*x) + w[3]*jnp.sin(6*np.pi*x) + 1.0)

def ansatz(G, t, x, w):
    return (1 - t/TAU)*u_init(x, w) + t/TAU + (t/TAU)*(x*(2-x)/4)*G

FEATP = None   # 冻结的 teacher_poly feature 参数

def teacher_op(tp, ab, u, t, x, w):
    fp, bp, tk = tp
    I = FE(fp, ab); B = BR(bp, u) * I; T = TR(tk, jnp.stack([t, x]))
    return ansatz(jnp.sum(B*T), t, x, w)

def student_op(p, ab, u, t, x, w):
    bp, tk = p
    I = FE(FEATP, ab)
    G = jnp.sum(I * BR(bp, u) * TR(tk, jnp.stack([t, x])))
    return ansatz(G, t, x, w)

def res_row(p, ab, u, t, x, w):
    """ 新残差：r = s_t − s_xx + α·s² + β·s（目标 sin(x)）。"""
    s = student_op(p, ab, u, t, x, w)
    s_t = grad(lambda tt: student_op(p, ab, u, tt, x, w))(t)
    s_xx = grad(grad(lambda xx: student_op(p, ab, u, t, xx, w)))(x)
    return s_t - s_xx + ALPHA_C*s**2 + BETA_C*s

# ================================================================== 第 3 部分 =
#        KMeans(100→50) 压缩（与 poly 流水线一致）
# ============================================================================

def compress(params, layer_idx, n_clusters):
    w, b = params[layer_idx]
    w_np, b_np = np.asarray(w), np.asarray(b)
    lab = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit_predict(w_np.T)
    new_w = np.zeros((w_np.shape[0], n_clusters)); new_b = np.zeros(n_clusters)
    for c in range(n_clusters):
        m = lab == c
        new_w[:, c] = w_np[:, m].mean(axis=1); new_b[c] = b_np[m].mean()
    out = list(params)
    out[layer_idx] = (jnp.asarray(new_w), jnp.asarray(new_b))
    wn, bn = params[layer_idx + 1]
    nw = np.zeros((n_clusters, np.asarray(wn).shape[1]))
    for c in range(n_clusters):
        nw[c, :] = np.asarray(wn)[lab == c].sum(axis=0)
    out[layer_idx + 1] = (jnp.asarray(nw), bn)
    return out

def prune(bp, tp, n=50):
    for i in range(5):
        bp = compress(bp, i, n)
    for i in range(6):
        tp = compress(tp, i, n)
    return bp, tp

# ================================================================== 第 4 部分 =
#                         数据构建（poly 口径）
# ============================================================================

def build_data(rng_seed=42):
    global FEATP
    with open('teacher_poly_params.pkl', 'rb') as fh:
        tpp = pickle.load(fh)
    FEATP = tpp[0]
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    x = np.linspace(0, L_DOMAIN, M_SENS); t = np.linspace(0, TAU, K_GRID)
    TT, XX = np.meshgrid(t, x)
    y0 = np.stack([TT.ravel(), XX.ravel()], 1).astype(np.float32)
    rng = np.random.default_rng(rng_seed)
    us, ys, ss, ws, abs_ = [], [], [], [], []
    for _ in range(NKD_SEEDS):
        wv = rng.uniform(-1, 1, 4).astype(np.float32)
        u0 = np.asarray(u_init(jnp.asarray(x), jnp.asarray(wv)))
        s = vmap(lambda tt, xx: teacher_op(tpp, ab, jnp.asarray(u0),
                                           tt, xx, jnp.asarray(wv)))(y0[:, 0], y0[:, 1])
        us.append(np.tile(u0, (len(y0), 1))); ys.append(y0)
        ss.append(np.asarray(s, np.float32)); ws.append(np.tile(wv, (len(y0), 1)))
        abs_.append(np.tile(np.array([ALPHA_C, BETA_C], np.float32), (len(y0), 1)))
    KD = dict(u=np.concatenate(us), y=np.concatenate(ys), s=np.concatenate(ss).ravel(),
              w=np.concatenate(ws), ab=np.concatenate(abs_))
    tr = np.random.default_rng(0).uniform(size=(N_RES, 2)).astype(np.float32)
    tr[:, 0] *= T_STUD; tr[:, 1] *= L_DOMAIN
    wv = (2*np.random.default_rng(1).uniform(size=(N_RES, 4)) - 1).astype(np.float32)
    xs = np.linspace(0, L_DOMAIN, M_SENS)
    u0r = (1.0 + wv[:, 0:1]*np.sin(np.pi*xs)[None, :] + wv[:, 1:2]*np.sin(2*np.pi*xs)[None, :]
           + wv[:, 2:3]*np.sin(4*np.pi*xs)[None, :] + wv[:, 3:4]*np.sin(6*np.pi*xs)[None, :]
           ).astype(np.float32)
    RES = dict(u=u0r, y=tr, s=np.sin(tr[:, 1]).astype(np.float32), w=wv,
               ab=np.tile(np.array([ALPHA_C, BETA_C], np.float32), (N_RES, 1)))
    return KD, RES

# ================================================================== 第 5 部分 =
#     小批量子空间能量（sgHMC 的核心对象）+ σ_k²/σ_r² MAP 处标定
# ============================================================================

UNF = None
CENTER = None
KD_G = None; RES_G = None

def kd_mse_mb(p, kidx):
    u = jnp.asarray(KD_G['u'])[kidx]; y = jnp.asarray(KD_G['y'])[kidx]
    s = jnp.asarray(KD_G['s'])[kidx]; w = jnp.asarray(KD_G['w'])[kidx]
    ab = jnp.asarray(KD_G['ab'])[kidx]
    pr = vmap(student_op, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((pr - s) ** 2)

def res_mse_mb(p, ridx):
    u = jnp.asarray(RES_G['u'])[ridx]; y = jnp.asarray(RES_G['y'])[ridx]
    s = jnp.asarray(RES_G['s'])[ridx]; w = jnp.asarray(RES_G['w'])[ridx]
    ab = jnp.asarray(RES_G['ab'])[ridx]
    r = vmap(res_row, in_axes=(None, 0, 0, 0, 0, 0))(p, ab, u, y[:, 0], y[:, 1], w)
    return jnp.mean((r - s) ** 2)

def make_energy():
    def U(x, kidx, ridx):
        p = UNF(x)
        return (0.5*kd_mse_mb(p, kidx)/SIGK2 + W_RES*0.5*res_mse_mb(p, ridx)/SIGR2
                + 0.5*LAMC*jnp.sum((x - CENTER)**2))
    def U_lik(x, kidx, ridx):
        p = UNF(x)
        return (0.5*kd_mse_mb(p, kidx)/SIGK2 + W_RES*0.5*res_mse_mb(p, ridx)/SIGR2)
    return U, U_lik

# ================================================================== 第 6 部分 =
#     Step 0：MAP 预热（Adam lr=1e-4）+ σ 标定
# ============================================================================

def adam_map(x0, steps=WARM_STEPS, seed=7, maploss='energy'):
    global CENTER, SIGK2, SIGR2
    CENTER = x0                                    # 预热阶段先验中心跟随起点
    cal_k = SIGK2 is None                       # 分别判断：外部已指定者不标定
    cal_r = SIGR2 is None
    if maploss == 'train':
        # 流水线 E2 配方（verify_fixed_energy / student_poly）：10·MSE_kd + 1·MSE_res。
        # 物理项相对权重 1/10（energy 配方在 σ=1 下只有 0.05），MAP 残差被认真压低。
        loss = jit(lambda x, ki, ri: 10.0*kd_mse_mb(UNF(x), ki)
                   + 1.0*res_mse_mb(UNF(x), ri))
    else:
        # 采样能量本身（旧默认）：σ=1/1 时 = 0.5·kd + 0.05·res
        if SIGK2 is None:
            globals()['SIGK2'] = 1.0
        if SIGR2 is None:
            globals()['SIGR2'] = 1.0
        loss = jit(lambda x, ki, ri: 0.5*kd_mse_mb(UNF(x), ki)/SIGK2
                   + W_RES*0.5*res_mse_mb(UNF(x), ri)/SIGR2)
    gl = jit(grad(loss))
    m = jnp.zeros_like(x0); v = jnp.zeros_like(x0)
    key = random.PRNGKey(seed)
    x = x0
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    for it in range(1, steps + 1):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g = gl(x, ki, ri)
        m = 0.9*m + 0.1*g; v = 0.999*v + 0.001*g*g
        x = x - LR_MAP*(m/(1-0.9**it))/(jnp.sqrt(v/(1-0.999**it)) + 1e-8)
        if it % 400 == 0:
            print('  map it=%4d loss=%.4f' % (it, float(loss(x, ki, ri))), flush=True)
    # --- 在 MAP 处标定噪声底（仅标定未显式指定的项）---
    kidx = jnp.arange(nkd); ridx = jnp.arange(nres)
    ek = float(kd_mse_mb(UNF(x), kidx)); er = float(res_mse_mb(UNF(x), ridx))
    if cal_k:
        globals()['SIGK2'] = max(ek, 1e-4)
    if cal_r:
        globals()['SIGR2'] = max(er, 1.0)
    print('  sigma: E_kd=%.2e E_res=%.2e -> sig_k2=%.2e(%s) sig_r2=%.2e(%s)'
          % (ek, er, SIGK2, 'calibrated' if cal_k else 'FIXED',
             SIGR2, 'calibrated' if cal_r else 'FIXED'), flush=True)
    return np.asarray(x, np.float32)

# ================================================================== 第 7 部分 =
#  sgHMC 主循环：全参数空间，单链，无 replica（对应 sgmcmc.py 的 Sampler）
# ============================================================================

def estimate_V(gU, x_map, key):
    """ 在 θ_MAP 处抽 V_NSAMPLE 个小批量的【似然】梯度，估计每坐标方差均值 V。
    （对应 sgmcmc.py 人工设定 V=0.1；此处实测。）"""
    gs = []
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    for _ in range(V_NSAMPLE):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        gs.append(np.asarray(gU(jnp.asarray(x_map), ki, ri)) * SSE_N)
    G = np.stack(gs)
    return float(G.var(axis=0, ddof=1).mean())

def sghmc_chain(x_map, seed=11):
    """ 全参数空间 sgHMC（无预条件、无子空间、无交换）：

        α = 1−m；β = 0.5·V·η；σ = √(2η(α−β))；噪声尺度 = σ·√T
        v ← m·v − η·g + σ√T·ξ ；θ ← θ + v

    小批量【似然】梯度做 GCAP=300 裁剪；收缩先验梯度 λ_c(θ−θ_MAP) 精确保留
    ——旧 PI1 版实证：把先验回复力一并裁掉会让链匀速逃逸到 ‖θ−θ_MAP‖≈100。"""
    U, U_lik = make_energy()
    gU = jit(grad(U_lik))                 # 似然部分的小批量梯度（先验另算）
    x = jnp.asarray(x_map, jnp.float32)
    key = random.PRNGKey(seed)

    # ---- 7.1 梯度噪声方差 V + β<α/2 稳定性检查 ----
    key, kv = random.split(key)
    if VFIX > 0:
        V = VFIX                               # 仓库做法：人工设定，不实测
    else:
        V = estimate_V(gU, x_map, kv)
    alpha = 1.0 - MOMENTUM
    eta = ETA0
    beta = 0.5 * V * eta
    while beta >= alpha * 0.5:
        eta *= 0.5
        beta = 0.5 * V * eta
    sigma = np.sqrt(2.0 * eta * (alpha - beta))
    scale = sigma * np.sqrt(TEMP)
    print('  sgHMC: V=%.2e  eta=%.2e  alpha=%.2f  beta=%.2e  sigma=%.2e  scale=%.2e'
          % (V, eta, alpha, beta, sigma, scale), flush=True)

    # ---- 7.2 主循环 ----
    v = np.zeros_like(x_map, np.float32)
    rngxi = np.random.default_rng(1000)                # 注入噪声 ξ ~ N(0, I_d)
    nkd, nres = KD_G['u'].shape[0], RES_G['u'].shape[0]
    samples, log_g, log_disp = [], [], []
    for it in range(SG_STEPS):
        key, k1, k2 = random.split(key, 3)
        ki = random.choice(k1, nkd, (BATCH_KD,), replace=False)
        ri = random.choice(k2, nres, (BATCH_RES,), replace=False)
        g_lik = np.asarray(gU(x, ki, ri), np.float32) * SSE_N   # SSE 缩放（×N）
        gn = np.linalg.norm(g_lik)
        gcap = GCAP_OVERRIDE if GCAP_OVERRIDE > 0 else GCAP * SSE_N
        if gn > gcap:                              # 裁剪上限：绝对覆盖或随能量缩放
            g_lik = g_lik * (gcap / gn)
        g = g_lik + LAMC * (np.asarray(x) - x_map) # 先验梯度精确保留（不裁剪）
        xi = rngxi.normal(size=x.shape[0]).astype(np.float32)
        v = MOMENTUM * v - eta * g + scale * xi        # 动量更新（含噪声注入）
        x = jnp.asarray(np.asarray(x) + v)             # 位置更新
        if it % 100 == 0:
            disp = np.linalg.norm(np.asarray(x) - x_map)
            log_g.append(float(gn)); log_disp.append(float(disp))
            print('  it=%4d |g_lik|=%.1f |v|=%.2e |x-MAP|=%.3f'
                  % (it, gn, np.linalg.norm(v), disp), flush=True)
        if it >= SG_BURN and (it - SG_BURN) % SG_THIN == 0:
            samples.append(np.asarray(x, np.float32))
    print('  chain: steps=%d samples=%d |x-MAP|: %.3f→%.3f'
          % (SG_STEPS, len(samples), log_disp[0], log_disp[-1]), flush=True)
    return np.stack(samples), log_g, log_disp

# ================================================================== 第 8 部分 =
#       评估与作图：data_test_poly part1 块 0（(α,β)=(−1,−1)，50 个新初值）
# ============================================================================

def build_eval_rows(n_show=8):
    data = scipy.io.loadmat('data_test_poly.mat')
    arr = np.asarray(data['u'], np.float32)[0:50]
    wall = np.asarray(data['w'], np.float32)
    tsel = np.linspace(0, T_STUD, 33); xsel = np.linspace(0, L_DOMAIN, 33)
    it = np.round(tsel/T_STUD*272).astype(int); ix = np.round(xsel/L_DOMAIN*160).astype(int)
    rows, truth = [], []
    for s in range(n_show):
        for a in range(33):
            for b in range(33):
                rows.append((s, tsel[a], xsel[b])); truth.append(arr[s, it[a], ix[b]])
    rows = np.array(rows, np.float32); truth = np.array(truth, np.float32)
    u0s = np.stack([arr[int(r[0])][0, ::4] for r in rows]).astype(np.float32)
    ws = wall[[int(r[0]) for r in rows]]
    ev = dict(u=u0s, t=rows[:, 1], x=rows[:, 2], w=ws)
    m_x1 = np.abs(rows[:, 2] - 1.0) < 1e-4
    return ev, truth, m_x1

def posterior_predict(theta_samples, ev):
    ab = jnp.asarray([ALPHA_C, BETA_C], jnp.float32)
    uA, tA, xA, wA = (jnp.asarray(ev[k]) for k in ('u', 't', 'x', 'w'))
    row_pred = jit(lambda xv: vmap(
        lambda u, t, x, w: student_op(UNF(xv), ab, u, t, x, w),
        in_axes=(0, 0, 0, 0))(uA, tA, xA, wA))
    mu = None; sq = None; kk = 0
    for xv in theta_samples:
        p = np.asarray(row_pred(jnp.asarray(xv, jnp.float32)), np.float32)
        mu = p if mu is None else mu + p
        sq = p*p if sq is None else sq + p*p
        kk += 1
    return mu/kk, np.sqrt(np.maximum(sq/kk - (mu/kk)**2, 0.0))

def picp_report(mu, sd, truth, t_rows):
    from scipy.stats import norm
    bands = {'in[0,.009]': t_rows <= 0.009,
             'bound[.009,.011]': (t_rows > 0.009) & (t_rows <= 0.011),
             'extrap(.011,.02]': t_rows > 0.011}
    relL2 = float(np.sqrt(np.mean((mu - truth)**2))/np.sqrt(np.mean(truth**2)))
    print('  后验均值 relL2 = %.4f' % relL2, flush=True)
    for name, m in bands.items():
        y, m_, s_ = truth[m], mu[m], sd[m]
        p90 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.95)*s_))
        p95 = float(np.mean(np.abs(y - m_) <= norm.ppf(0.975)*s_))
        print('  %-18s n=%5d PICP90=%.3f PICP95=%.3f mean_sd=%.4f'
              % (name, m.sum(), p90, p95, float(s_.mean())), flush=True)

# ================================================================== 第 9 部分 =
#                                  主流程
# ============================================================================

def main():
    global KD_G, RES_G, UNF, CENTER
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--sigk2', type=float, default=0,
                    help='>0 则固定 sig_k2（默认 0 = MAP 处标定）')
    ap.add_argument('--sigr2', type=float, default=0,
                    help='>0 则固定 sig_r2（物理项信息精确，建议不标定）')
    ap.add_argument('--nkd', type=int, default=0, help='>0 覆盖 KD 种子数（demo=60，流水线=250）')
    ap.add_argument('--nres', type=int, default=0, help='>0 覆盖物理配点数（demo=8000，流水线=100000）')
    ap.add_argument('--warm', type=int, default=0, help='>0 覆盖 MAP 预热步数（demo=1200，流水线=5000）')
    ap.add_argument('--bkd', type=int, default=0, help='>0 覆盖 KD 小批量（demo=2048，流水线=20000）')
    ap.add_argument('--bres', type=int, default=0, help='>0 覆盖 RES 小批量（demo=1024）')
    ap.add_argument('--maploss', type=str, default='energy', choices=['energy', 'train'],
                    help="MAP 预热损失：energy=采样能量；train=流水线配方 10·kd+1·res")
    ap.add_argument('--lamc', type=float, default=0, help='>0 覆盖收缩先验 λ_c（demo=500）')
    ap.add_argument('--sse', type=int, default=0,
                    help='>0 则似然按求和形式缩放（=N，reSGMCMC 的 loss*total 做法）')
    ap.add_argument('--T', type=float, default=0, help='>0 覆盖采样温度 TEMP（reSGMCMC 用 0.01）')
    ap.add_argument('--eta', type=float, default=0, help='>0 覆盖步长 η（SSE 下建议 2e-6）')
    ap.add_argument('--vfix', type=float, default=0,
                    help='>0 人工固定梯度噪声方差 V（reSGMCMC 仓库做法 V=0.1，不实测）')
    ap.add_argument('--gcap', type=float, default=0,
                    help='>0 绝对覆盖似然梯度裁剪上限（默认 GCAP·SSE_N）')
    args = ap.parse_args()
    if args.nkd > 0:
        globals()['NKD_SEEDS'] = args.nkd
    if args.nres > 0:
        globals()['N_RES'] = args.nres
    if args.bkd > 0:
        globals()['BATCH_KD'] = args.bkd
    if args.bres > 0:
        globals()['BATCH_RES'] = args.bres
    warm_steps = args.warm if args.warm > 0 else WARM_STEPS
    if args.lamc > 0:
        globals()['LAMC'] = args.lamc
    if args.T > 0:
        globals()['TEMP'] = args.T
    if args.eta > 0:
        globals()['ETA0'] = args.eta
    if args.vfix > 0:
        globals()['VFIX'] = args.vfix
    globals()['GCAP_OVERRIDE'] = args.gcap if args.gcap > 0 else 0.0
    globals()['SSE_N'] = float(args.sse) if args.sse > 0 else 1.0
    if args.sigk2 > 0:
        globals()['SIGK2'] = args.sigk2
    if args.sigr2 > 0:
        globals()['SIGR2'] = args.sigr2
    print('devices: %s | (alpha,beta)=(%g,%g)' % (jax.devices(), ALPHA_C, BETA_C), flush=True)

    # ---- 9.1 数据与模型准备：teacher_poly → KMeans 压缩 → 展平 x0 ----
    KD, RES = build_data()
    KD_G, RES_G = KD, RES
    with open('teacher_poly_params.pkl', 'rb') as fh:
        _, bp0, tp0 = pickle.load(fh)
    p0 = prune(bp0, tp0, 50)
    xr, unf = ravel_pytree(p0)
    UNF = unf
    x0 = jnp.asarray(xr, jnp.float32)
    print('student d=%d | KD rows=%d | RES rows=%d' %
          (x0.shape[0], KD['u'].shape[0], RES['u'].shape[0]), flush=True)

    # ---- 9.2 MAP 预热 + σ 标定（先验中心 = MAP）----
    x_map = adam_map(x0, steps=warm_steps, maploss=args.maploss)
    CENTER = jnp.asarray(x_map)
    print('MAP done (%.0fs)' % (time.time()-T0), flush=True)

    # ---- MAP 自身的预测精度（对照：采样散布把均值拉差了多少）----
    ev0, truth0, _ = build_eval_rows()
    mu_map, _ = posterior_predict([x_map], ev0)
    print('MAP-only relL2 = %.4f'
          % float(np.sqrt(np.mean((mu_map - truth0)**2))/np.sqrt(np.mean(truth0**2))),
          flush=True)

    # ---- 9.3 全参数空间 sgHMC（无子空间，无 replica）----
    samples, log_g, log_disp = sghmc_chain(x_map)
    print('sgHMC samples=%d |g_lik|: %.1f→%.1f |x-MAP|: %.3f→%.3f (%.0fs)'
          % (len(samples), log_g[0], log_g[-1], log_disp[0], log_disp[-1],
             time.time()-T0), flush=True)

    # ---- 9.4 后验预测与校准 ----
    ev, truth, m_x1 = build_eval_rows()
    mu, sd = posterior_predict(samples, ev)
    print('== full-space sgHMC(poly) posterior predictive ==', flush=True)
    picp_report(mu, sd, truth, ev['t'])

    # ---- 9.5 σ(t) 剖面图 + 链位移诊断 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tvals = ev['t'][m_x1]; order = np.argsort(tvals)
    axes[0].plot(tvals[order], sd[m_x1][order], 'o-', ms=3)
    axes[0].axvline(TAU, color='gray', ls='--', label=r'$T^{teacher}$')
    axes[0].set_xlabel('t'); axes[0].set_ylabel('posterior sd'); axes[0].legend()
    axes[0].set_title('full-space sgHMC(poly): sd(t) @ x=1')
    axes[1].plot(log_disp, lw=1)
    axes[1].set_xlabel('checkpoint (every 100 steps)')
    axes[1].set_title(r'$\|\theta-\theta_{MAP}\|$ (chain mixing)')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'fullsghmc_poly_result.png')
    plt.savefig(out, dpi=110); plt.close()
    np.savez(os.path.join(OUT_DIR, 'fullsghmc_poly_result.npz'),
             samples=samples, mu=mu, sd=sd, truth=truth,
             t=ev['t'], x=ev['x'], log_g=log_g, log_disp=log_disp)
    print('saved -> %s | FULLSGHMC-POLY-DEMO-DONE %.0fs' % (out, time.time()-T0), flush=True)

if __name__ == '__main__':
    main()
