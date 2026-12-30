from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np,csv,sys
from collect import M,P,out
import os
font=os.environ['CJK_FONT']
fm.fontManager.addfont(font)
dark='#18334a';blue='#0166af';rust='#c65420';gray='#526c81';line='#d9e3ec';teal='#087e79'
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,'text.color':dark,'axes.labelcolor':gray,'axes.titlecolor':dark,'axes.titlesize':13,'axes.titlepad':11,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':line,'axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.titlelocation':'left'})
def rows(file):
    with open(out/(file+'.csv'),encoding='utf-8-sig') as f:
        return [{k:(x if k in ['method','domain','metric'] else float(x or "nan")) for k,x in r.items()} for r in csv.DictReader(f)]
def save(fig,stem):
    for t,dpi in [('.pdf',210),('.png',220),('_preview.png',94)]:fig.savefig(out/(stem+t),facecolor='white',dpi=dpi)
    plt.close(fig)
def headline(fig,h,sub,foot):
    fig.text(.056,.957,h,fontsize=19,weight='bold',va='top')
    fig.text(.056,.89,sub,fontsize=11.5,color=gray,va='top')
    fig.text(.056,.026,foot,fontsize=10,color=gray)
def labels(fig,items,y=.96):
    fig.legend(handles=[Line2D([],[],color=c,lw=2.4,ls=s,label=t) for c,s,t in items],loc='upper right',bbox_to_anchor=(.968,y),frameon=False,ncol=len(items),handlelength=2.7,columnspacing=1.6)
def noise():
    fig,axes=plt.subplots(2,2,figsize=(12.8,7.5))
    fig.subplots_adjust(left=.083,right=.962,top=.77,bottom=.143,hspace=.48,wspace=.18)
    headline(fig,'训练标签中的高斯噪声','Burgers–KdV    /    第 1 组参数，第 1 个训练初值    /    t = 0.5 的空间剖面','各档共用标准正态随机数，初值和两个周期端点的一致性保持不变。噪声强度以全体非初始时刻训练标签的均方根为基准。')
    labels(fig,[(dark,'-','干净参考解'),(rust,'-','训练标签')])
    x=np.linspace(0,1,26)
    y=np.load('../train.npy')[0,-1]
    for ax,p in zip(axes.flat,P):
        v=np.load(f'n{p}/train.npy')[0,-1] if p else y
        ax.plot(x,y,color=dark,lw=2.6)
        ax.plot(x,v,color=rust,lw=1.1,marker='o',ms=4,markeredgewidth=.6,mec='white')
        ax.set_title(f'{p}%   /   σ = {p*.001737924:.5f}')
        ax.grid(axis='y',color=line,lw=.7)
        ax.set_xlim(-.015,1.015);ax.set_ylim(y.min()-.052,y.max()+.052)
        if ax in axes[1]:ax.set_xlabel('空间 x')
        if ax in axes[:,0]:ax.set_ylabel('解 u')
    save(fig,'training_noise')
def ablate():
    data={(r['noise_pct'],r['method']):r for r in rows('summary') if r['domain']=='all'}
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    fig.subplots_adjust(left=.088,right=.953,top=.779,bottom=.137,hspace=.48,wspace=.22)
    headline(fig,'sgHMC 的后验温度对照','Burgers–KdV    /    9 组方程参数 × 100 个测试初值    /    在相同含噪训练权重上进行配对比较',
    '横轴为训练噪声强度。误差线为 4 次采样间的标准差。区间评分同时惩罚过宽和漏覆盖，数值越低越好。')
    labels(fig,[(gray,'--','固定温度'),(blue,'-','随噪声放缩')])
    for ax,(key,mul,ttl) in zip(axes.flat,[('relL2',100,'全域相对 L² 误差（%）'),('coverage90',100,'90% 区间覆盖率（%）'),('width90',1000,'90% 区间宽度 × 1000'),('IS90',1000,'90% 区间评分 × 1000')]):
        if key=='coverage90':
            ax.axhline(90,ls=':',color=rust,lw=1.5)
            ax.text(.97,90,'目标 90%',color=rust,ha='right',va='bottom',transform=ax.get_yaxis_transform(),fontsize=9)
        for i,(m,c,ls) in enumerate([('fixed',gray,'--'),('sgHMC',blue,'-')]):
            y=np.array([data[p,m][key] for p in P])*mul
            err=np.array([data[p,m][key+'_sd_seeds'] for p in P])*mul
            ax.errorbar(P,y,yerr=err,color=c,ls=ls,lw=2.0,marker=['s','o'][i],mfc=['white',blue][i],ms=6.7,capsize=3,elinewidth=1.3)
        ax.set_title(ttl,weight='bold')
        ax.grid(axis='y',color=line,lw=.75)
        ax.set_xticks(P,[f'{p}%' for p in P])
        ax.set_xlim(-.38,10.45)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=.16)
        if key=='coverage90':
            lo,hi=ax.get_ylim();ax.set_ylim(lo,min(100,hi))
        if ax in axes[1]:ax.set_xlabel('训练噪声强度')
    save(fig,'temperature')
def timepanel(case=False):
    data=rows('case01' if case else 'time_grid')
    fig,axes=plt.subplots(2,4,figsize=(14.4,7.4))
    fig.subplots_adjust(left=.072,right=.969,top=.75,bottom=.149,hspace=.33,wspace=.145)
    h='第 1 组参数与第 1 个测试初值' if case else '全部 900 条测试轨迹'
    headline(fig,'sgHMC 的误差与不确定性','Burgers–KdV    /    '+h+'    /    每次 160 个预测样本，取 4 次运行均值',
        'T 为采样温度。纵轴为幅值 × 1000，浅蓝区域为监督数据之外的时段。物理约束持续至 t = 2。')
    labels(fig,[(rust,'-','真实误差 RMSE'),(blue,'--','预测标准差的均方根')])
    mx=max(max(r['RMSE'],r['RMS_std']) for r in data if r['method'] in ['sgHMC','fixed'])*1000
    for i,m in enumerate(['fixed','sgHMC']):
        for k,p in enumerate(P):
            ax=axes[i,k];r=[v for v in data if v['method']==m and v['noise_pct']==p]
            if i==0:ax.set_title(f'训练噪声  {p}%',loc='center',weight='bold',pad=14)
            ax.axvspan(.5,2,color='#edf5fb',zorder=-2)
            ax.axvline(.5,ls=':',color=gray,lw=1)
            for f,c,s in [('RMSE',rust,'-'),('RMS_std',blue,'--')]:
                ax.plot([q['t'] for q in r],[q[f]*1000 for q in r],ls=s,color=c,lw=2.25)
            ax.set_xticks([0,.5,1,1.5,2],['0','0.5','1','1.5','2']);ax.set_xlim(0,2)
            ax.set_ylim(0,mx*1.2);ax.grid(axis='y',color=line,lw=.7)
            if k==0:ax.set_ylabel(['固定温度','放缩温度'][i],fontsize=12,weight='bold',labelpad=12)
            else:ax.tick_params(labelleft=False)
            ax.text(.31,.945,f'T = {0.01*(1 if not i else 1+(p/5)**2):g}',transform=ax.transAxes,va='top',fontsize=10,color=gray)
            if i:ax.set_xlabel('时间 t')
    save(fig,'case01_panels' if case else 'time_panels')
def matrix():
    data={(r['noise_pct'],r['method']):r for r in rows('summary') if r['domain']=='all'}
    fig,axes=plt.subplots(2,2,figsize=(13,8.4))
    fig.subplots_adjust(left=.144,right=.953,top=.783,bottom=.122,hspace=.5,wspace=.38)
    headline(fig,'五种方法在含噪训练下的表现','Burgers–KdV   /   每列为一档噪声强度   /   各方法按相同方差因子调整各自的不确定性参数',
      '蓝色越深表示误差或评分越低。覆盖率图中白色表示 90% 目标，蓝色表示覆盖不足，橙色表示过度覆盖。')
    for ax,(metric,ttl,mul) in zip(axes.flat,[('relL2','全域相对 L² 误差（%）',100),('outside','外推相对 L² 误差（%）',100),('coverage90','90% 区间覆盖率（%）',100),('IS90','90% 区间评分 × 1000',1000)]):
        alt={(r['noise_pct'],r['method']):r for r in rows('summary') if r['domain']=='outside'}
        mat=np.array([[(alt[p,m]['relL2'] if metric=='outside' else data[p,m][metric])*mul for p in P] for m in M[3:]])
        if metric=='coverage90':
            norm=mpl.colors.TwoSlopeNorm(90,0,100)
            cmap=LinearSegmentedColormap.from_list('cov',['#174e7a','#f6f9fa','#dc752f'])
        else:
            norm=mpl.colors.Normalize(mat.min(),mat.max())
            cmap=LinearSegmentedColormap.from_list('score',['#095989','#83bed9','#eff6fa'])
        ax.imshow(mat,aspect='auto',cmap=cmap,norm=norm)
        ax.set_title(ttl,weight='bold',pad=13)
        ax.set_xticks(range(4),[f'{p}%' for p in P]);ax.set_yticks(range(5),['sgHMC','EKI','MC Dropout','SGLD','pSGLD'])
        for (i,k),val in np.ndenumerate(mat):
            color='white' if np.dot(cmap(norm(val))[:3],[.299,.587,.114])<.57 else dark
            ax.text(k,i,f'{val:.2f}',color=color,va='center',ha='center',fontsize=11.2)
    save(fig,'methods')
if __name__=='__main__':
    if 'noise' in sys.argv:noise()
    if 'sg' in sys.argv:ablate();timepanel(False);timepanel(True)
    if 'all' in sys.argv:matrix()
