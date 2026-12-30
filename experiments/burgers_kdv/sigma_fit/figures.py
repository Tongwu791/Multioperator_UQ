from itertools import product
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np,csv,sys
from analyse import models,P,out
import os
font=os.environ['CJK_FONT']
fm.fontManager.addfont(font)
dark='#18334a';blue='#0166af';rust='#c65420';gray='#526c81';line='#d9e3ec';teal='#087e79'
mpl.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,'text.color':dark,'axes.labelcolor':gray,'axes.titlecolor':dark,'axes.titlesize':13,'axes.titlepad':11,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':line,'axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,'pdf.fonttype':42,'axes.titlelocation':'left'})
def rows(file):
    with open(out/(file+'.csv'),encoding='utf-8-sig') as f:
        return [{k:(x if k in ['model','mode','contrast','domain','metric'] else float(x or "nan")) for k,x in r.items()} for r in csv.DictReader(f)]
def save(fig,stem):
    for t,dpi in [('.pdf',210),('.png',220),('_preview.png',94)]:fig.savefig(out/(stem+t),facecolor='white',dpi=dpi)
    plt.close(fig)
def headline(fig,h,sub,foot):
    fig.text(.056,.957,h,fontsize=19,weight='bold',va='top')
    fig.text(.056,.89,sub,fontsize=11.5,color=gray,va='top')
    fig.text(.056,.026,foot,fontsize=10,color=gray)
def labels(fig,items,y=.96):
    fig.legend(handles=[Line2D([],[],color=c,lw=2.4,ls=s,label=t) for c,s,t in items],loc='upper right',bbox_to_anchor=(.968,y),frameon=False,ncol=len(items),handlelength=2.7,columnspacing=1.6)
sigma=np.array(P)/100
lab={'teacher':'教师模型','student':'学生模型'}
def style(ax):
    ax.grid(axis='y',color=line,lw=.7)
    ax.set_xticks(sigma,['0','0.01','0.03','0.05'])
    ax.set_xlim(-.002,.052)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(y=.16)
def base(what):
    r={(a['model'],a['mode'],a['domain'],a['sigma']):a for a in rows('summary')}
    fig,axes=plt.subplots(2,2,figsize=(13.1,7.95))
    fig.subplots_adjust(left=.087,right=.958,top=.775,bottom=.136,hspace=.5,wspace=.215)
    if what=='point':
        headline(fig,'训练噪声如何影响预测误差','Burgers–KdV    /    确定性教师和学生    /    每档在 9 组方程参数、900 条干净测试轨迹上评估',
            '横轴为高斯噪声的绝对标准差 σ。仅学生使用覆盖 [0, 2] 的物理约束。教师外推误差较大，右列单独设纵轴。')
        labels(fig,[(rust,'-','教师'),(blue,'-','学生')])
    else:
        headline(fig,'误差与模型不确定性是否同步','sgHMC    /    高斯观测似然    /    9 组参数 × 100 个测试初值    /    每次保留 160 个样本',
        '纵轴为幅值 × 1000。蓝线仅表示模型对干净解的预测离散度。教师只在 [0, 0.5] 训练，学生还使用 [0, 2] 的物理约束。')
        labels(fig,[(rust,'-','均值预测 RMSE'),(blue,'--','模型不确定性')])
    for k,b in enumerate(['inside','outside']):
        for i in range(2):
            ax=axes[i,k]
            if what=='point':
                ttl=['RMSE × 1000','相对 L² 误差（%）'][i]
                key=['rmse','relL2'][i]
                for m,col in zip(models,[rust,blue]):
                    v=np.array([r[m,'point',b,p][key] for p in sigma])*[1000,100][i]
                    ax.plot(sigma,v,color=col,lw=2,marker='o' if m=='teacher' else 's',ms=6)
                    for f,val in enumerate(v):
                        offset=9 if (m=='teacher') else -16
                        if k==1 and m=='student':offset=9
                        if k==0:
                            other='student' if m=='teacher' else 'teacher'
                            offset=9 if r[m,'point',b,sigma[f]][key]>=r[other,'point',b,sigma[f]][key] else -16

                        ax.annotate(f'{val:.2f}',(sigma[f],val),xytext=(0,offset),textcoords='offset points',ha='center',color=col,fontsize=9)
                ax.set_ylim(bottom=0 if k else None)
            else:
                m=models[i];ttl=lab[m]
                for key,mode,col,ls in [('rmse','matched',rust,'-'),('rms_sd','matched',blue,'--')]:
                    v=np.array([r[m,mode,b,p][key] for p in sigma])*1000
                    err=np.array([r[m,mode,b,p][key+'_sd_seeds'] for p in sigma])*1000
                    ax.errorbar(sigma,v,yerr=err,lw=2.1,ls=ls,marker='o' if ls=='-' else 's',ms=6,elinewidth=1.1,capsize=3,color=col)
            ax.set_title(['监督时段  [0, 0.5]','外推时段  (0.5, 2]'][k]+'    /    '+ttl,weight='bold')
            style(ax)
            if what=='point':
                lo,hi=ax.get_ylim();z=hi-lo;ax.set_ylim(max(0,lo-.22*z),hi+.20*z)
            if i:ax.set_xlabel('绝对噪声标准差 σ')
    save(fig,what)
def curves(case=False):
    data=rows('case01' if case else 'time_grid')
    fig,axes=plt.subplots(2,4,figsize=(14.2,7.6))
    fig.subplots_adjust(left=.076,right=.966,top=.746,bottom=.139,hspace=.34,wspace=.15)
    headline(fig,'真实误差与模型不确定性的时间演化',('第 1 组参数的第 1 个测试初值' if case else '全部 900 条测试轨迹')+'   /   sgHMC    /    训练与采样使用相同观测 σ，T = 0.01',
        '纵轴为幅值 × 1000，每行共用刻度。教师仅画监督时段，学生画至 t = 2，浅蓝色为超出监督数据的时段。')
    labels(fig,[(rust,'-','均值预测 RMSE'),(blue,'--','模型不确定性')])
    for i,m in enumerate(models):
        sub=[a for a in data if a['model']==m and a['mode']=='matched' and (i or a['t']<=.5)]
        mx=max(max(q['rmse'],q['rms_sd']) for q in sub)*1000
        for k,p in enumerate(sigma):
            ax=axes[i,k];a=[r for r in sub if r['sigma']==p]
            if not i:ax.set_title(f'σ = {p:g}',loc='center',weight='bold',pad=13)
            else:
                ax.axvspan(.5,2,color='#ebf4fa')
                ax.axvline(.5,color=gray,ls=':',lw=1)
            for key,col,ls in [('rmse',rust,'-'),('rms_sd',blue,'--')]:
                ax.plot([q['t'] for q in a],[q[key]*1000 for q in a],ls=ls,color=col,lw=2.15)
            ax.set_ylim(0,mx*1.12);ax.set_xlim(0,2 if i else .5)
            ax.set_xticks([0,.5,1,1.5,2] if i else np.arange(6)/10,['0','0.5','1','1.5','2'] if i else ['0','0.1','0.2','0.3','0.4','0.5'])
            ax.grid(axis='y',color=line,lw=.7)
            if not k:ax.set_ylabel(lab[m],labelpad=9)
            else:ax.tick_params(labelleft=False)
            if i:ax.set_xlabel('时间 t')
    save(fig,'case01' if case else 'time_grid')
def contrast():
    stats={(r['model'],r['sigma'],r['mode'],r['domain']):r for r in rows('summary')}
    obs={(r['model'],r['sigma'],r['mode']):r for r in rows('new_measurements')}
    fig,axes=plt.subplots(2,2,figsize=(13.2,8.2))
    fig.subplots_adjust(left=.092,right=.963,top=.768,bottom=.142,hspace=.53,wspace=.24)
    headline(fig,'相同训练数据下，改变似然标准差的影响','Burgers–KdV    /    训练和采样均采用对应的似然标准差    /    每组 900 条轨迹，4 次采样',
     '横轴为实际训练噪声。上排评估干净解，下排评估独立生成的含噪观测。虚线表示 90% 目标。')
    labels(fig,[(gray,'-','固定 0.01'),(blue,'-','匹配噪声')],y=.951)
    for ax,(key,title,mul) in zip(axes.flat,[('relL2','监督时段相对 L² 误差（%）',100),('rms_sd','监督时段模型不确定性 × 1000',1000),('coverage90','新观测的 90% 区间覆盖率（%）',100),('IS90','新观测的区间评分 × 1000',1000)]):
        ax.set_title(title,weight='bold',pad=13)
        for i,(mode,color) in enumerate([('control',gray),('matched',blue)]):
            vals=[]
            for p,m in product([.03,.05],models):
                v=obs[m,p,mode] if key in ('coverage90','IS90') else stats[m,p,mode,'inside']
                vals.append(v[key]*mul)
            pos=np.array([0,1,2.35,3.35])+(i-.5)*.37
            ax.bar(pos,vals,width=.34,color=color)
            for x,y in zip(pos,vals):ax.annotate(f'{y:.2f}' if mul==100 or key=='rms_sd' else f'{y:.1f}',(x,y),ha='center',va='bottom',xytext=(0,4),textcoords='offset points',fontsize=9.8)
        ax.set_xticks([0,1,2.35,3.35],['教师 0.03','学生 0.03','教师 0.05','学生 0.05'])
        ax.set_ylim(0,ax.get_ylim()[1]*1.15)
        ax.grid(axis='y',color=line,lw=.7)
        if key=='coverage90':ax.axhline(90,ls='--',color=rust,lw=1.3)
    save(fig,'sigma_control')
def measurement():
    fig,axes=plt.subplots(1,2,figsize=(12.9,6.1))
    fig.subplots_adjust(left=.078,right=.957,top=.75,bottom=.2,wspace=.18)
    headline(fig,'模型不确定性与观测噪声','独立含噪测试观测    /    0 < t ≤ 0.5    /    9 组方程参数 × 100 个测试初值    /    sgHMC',
     '总标准差将模型方差与已知观测噪声方差相加后开方。观测噪声只用于预测新测量，外推阶段不额外添加。')
    labels(fig,[(rust,'-','观测 RMSE'),(blue,'--','总标准差'),(teal,'-','模型标准差')])
    stats={(r['model'],r['sigma']):r for r in rows('summary') if r['domain']=='positive' and r['mode']=='matched'}
    obs={(r['model'],r['sigma']):r for r in rows('new_measurements') if r['mode']=='matched'}
    top=1000*max(max(q['rms_total_sd'],q['rmse']) for q in obs.values())
    for ax,m in zip(axes,models):
        for source,key,col,ls,mk in [(obs,'rmse',rust,'-','o'),(obs,'rms_total_sd',blue,'--','s'),(stats,'rms_sd',teal,'-','D')]:
            v=np.array([source[m,p][key] for p in sigma])*1000
            ax.plot(sigma,v,ls=ls,color=col,lw=2.2,marker=mk,ms=6.5,mfc='white' if mk=='s' else col)
        style(ax);ax.set_title(lab[m],weight='bold');ax.set_ylim(0,top*1.1)
        ax.set_xlabel('训练噪声标准差 σ')
    axes[0].set_ylabel('幅值 × 1000')
    save(fig,'observations')
if __name__=='__main__':
    if 'point' in sys.argv:base('point')
    if 'main' in sys.argv:base('compare');curves();curves(True);measurement()
    if 'end' in sys.argv:contrast()
