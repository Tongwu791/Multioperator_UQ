from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.colors import LinearSegmentedColormap
import os
font=os.environ['CJK_FONT']
fm.fontManager.addfont(font)
F=fm.FontProperties(fname=font).get_name()
dark='#162f47';light='#597188';line='#dce4ec'; blue='#006BB6';rust='#D45224'; teal='#00857a'
plt.rcParams.update({'font.family':F,'font.size':11,'axes.titlesize':13,'axes.labelcolor':light,'axes.edgecolor':line,'text.color':dark,'axes.titlecolor':dark,'xtick.color':light,'ytick.color':light,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.unicode_minus':False,'axes.axisbelow':True})
out=Path('report')
names=['sgHMC','EKI','Dropout','SGLD','pSGLD']
labels=['sgHMC','EKI','MC Dropout','SGLD','pSGLD']
colors=[blue,'#805ca2','#d26132',teal,'#997112']
def read(name):
    with open(out/(name+'.csv'),encoding='utf-8-sig') as f:
        return [{k:(v if k in ['domain','method'] else float(v)) for k,v in d.items()} for d in csv.DictReader(f)]
def title(fig,h,sub,foot):
    fig.text(.055,.953,h,fontsize=20,weight='bold',va='top')
    fig.text(.055,.888,sub,fontsize=11.5,color=light,va='top')
    fig.text(.055,.027,foot,color=light,fontsize=10)
def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(out/(name+'.'+ext),dpi=215,facecolor='white')
    fig.savefig(out/(name+'_preview.png'),dpi=94,facecolor='white')
    plt.close(fig)
def axes_time(ax):
    ax.axvspan(.5,2,color='#edf4f9',zorder=-3)
    ax.axvline(.5,ls='--',lw=1,color='#7295b1')
    ax.grid(axis='y',color=line,lw=.7)
    ax.set_xticks([0,.5,1,1.5,2],['0','0.5','1','1.5','2'])
    ax.set_xlim(0,2)
def panels(case):
    rows=read('case01' if case else 'time_grid')
    fig,axs=plt.subplots(2,3,figsize=(13.6,7.6))
    fig.subplots_adjust(left=.072,right=.954,bottom=.145,top=.77,wspace=.24,hspace=.50)
    title(fig,'单个初值的误差与不确定性' if case else '九组方程参数下的误差与不确定性',
       ('Burgers–KdV   /   ε = 0.01，δ = 0.0001   /   第 1 个测试初值' if case else 'Burgers–KdV   /   9 组参数 × 100 个测试初值')+'   /   实线与虚线均取 4 次运行的均值',
       '独立生成初值  ·  每次 160 个预测样本  ·  蓝色底纹表示超出监督数据的时段，方程约束持续至 t = 2。')
    t=np.linspace(0,2,101)
    mx=max(max(r['RMSE'],r['RMS_std']) for r in rows)*1000
    for ax,name,label in zip(axs.flat,names,labels):
        r=[q for q in rows if q['method']==name]
        e=np.array([q['RMSE'] for q in r])*1000
        std=np.array([q['RMS_std'] for q in r])*1000
        axes_time(ax)
        ax.plot(t,e,color=rust,lw=2.25)
        ax.plot(t,std,color=blue,lw=2.25,ls=(0,(4,2)))
        ax.set_ylim(0,mx*1.09)
        ax.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
        ax.set_title(label,loc='left',weight='bold',pad=9)
        if ax in axs[1]:ax.set_xlabel('时间 t')
        if ax in axs[:,0]:ax.set_ylabel('幅值 × 1000')
    ax=axs.flat[-1];ax.axis('off')
    if case:
        y=np.load('test.npy')[0]
        ax.set_title('同一初值的参考解',loc='left',weight='bold',pad=9)
        vmax=np.max(abs(y))
        im=ax.imshow(y.T,extent=(0,2,0,1),aspect='auto',origin='lower',cmap='RdBu_r',vmin=-vmax,vmax=vmax)
        ax.axis('on');ax.set_ylabel('空间 x');ax.set_xlabel('时间 t')
        ax.axvline(.5,ls='--',color=dark,lw=1)
        ax.set_yticks([0,.5,1]);ax.set_xticks([0,.5,1,1.5,2],['0','0.5','1','1.5','2'])
        cax=ax.inset_axes([1.025,0,.035,1])
        cb=fig.colorbar(im,cax=cax);cb.ax.tick_params(labelsize=8)
    else:
        ax.axis('on');axes_time(ax)
        for name,col in zip(names,colors):
            ax.plot(t,[100*q['coverage90'] for q in rows if q['method']==name],color=col,lw=1.7)
        ax.set_ylim(-2,103);ax.axhline(90,color=dark,ls=':',lw=1.2)
        ax.set_title('90% 区间覆盖率（%）',loc='left',weight='bold',pad=9)
        ax.set_xlabel('时间 t')
        for a,col in zip(axs.flat,colors):a.title.set_color(col);a._left_title.set_color(col)
    fig.legend(handles=[Line2D([],[],color=rust,lw=2.4,label='真实误差  RMSE'),Line2D([],[],color=blue,lw=2.4,ls='--',label='预测标准差的均方根')],loc='upper right',bbox_to_anchor=(.974,.962),frameon=False,ncol=2,handlelength=2.9)
    save(fig,'case01_panels' if case else 'time_panels')
def comparison():
    rows={(r['method'],r['domain']):r for r in read('summary')}
    fig,axs=plt.subplots(2,2,figsize=(13.2,8.3))
    fig.subplots_adjust(left=.135,right=.962,top=.783,bottom=.133,hspace=.51,wspace=.41)
    title(fig,'Burgers–KdV   /   五种不确定性量化方法','9 组参数 × 100 个测试初值   /   全时域 [0, 2]   /   同一学生模型下重复 4 次，每次 160 个预测样本',
          '独立生成初值  ·  误差线为 4 次运行间的样本标准差。耗时为单参数、单次运行的增量，不含公共训练、编译与预测。')
    for ax,(metric,ttl,mul,fmt) in zip(axs.flat,[('relL2','平均相对 L² 误差（%）',100,'.2f'),('coverage90','90% 区间实际覆盖率（%）',100,'.2f'),('IS90','90% 区间评分 × 1000（越低越好）',1000,'.1f'),('UQ_seconds','不确定性量化耗时（秒）',1,'.2f')]):
        v=np.array([rows[m,'all'][metric] for m in names])*mul
        sd=np.nan_to_num(np.array([rows[m,'all'][metric+'_sd_seeds'] for m in names])*mul)
        ax.barh(range(5),v,color=colors,height=.5)
        ax.errorbar(v,range(5),xerr=sd,fmt='none',color=dark,lw=1.1,capsize=2)
        ax.set_yticks(range(5),labels);ax.set_ylim(4.65,-.65);ax.grid(axis='x',color=line,lw=.7)
        ax.set_title(ttl,loc='left',weight='bold',pad=14)
        mx=(v+sd).max()
        if metric=='coverage90':mx=100;ax.axvline(90,ls='--',lw=1.3,color=dark)
        ax.set_xlim(0,mx*1.23)
        for i,z in enumerate(v):
            xx=z+sd[i]+.023*mx
            if metric=='coverage90' and 80<xx<92:xx=92
            ax.text(xx,i,format(z,fmt),va='center',fontsize=10.5)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    save(fig,'comparison')
def calibration():
    rows={(r['method'],r['domain']):r for r in read('summary')}
    fig,axs=plt.subplots(1,2,figsize=(13.2,7.2))
    fig.subplots_adjust(left=.085,right=.95,top=.764,bottom=.19,wspace=.26)
    title(fig,'预测区间的覆盖率与宽度','Burgers–KdV   /   全部 900 条测试轨迹   /   正态近似区间   /   各次运行分别计算后取均值',
      '独立生成初值  ·  左图对角线上方表示覆盖偏高，下方表示覆盖不足。右图比较 90% 区间的空间与时间平均宽度。')
    qs=np.array([10,20,30,40,50,60,70,80,90,95,99])
    ax=axs[0];ax.plot([0,100],[0,100],ls='--',color=light,lw=1.2)
    for m,col,l in zip(names,colors,labels):
        ax.plot(qs,[100*rows[m,'all']['coverage'+str(p)] for p in qs],color=col,label=l,lw=2.2,marker='o',ms=4)
    ax.set(xlim=(0,100),ylim=(-1,102),xlabel='名义覆盖率（%）',ylabel='实际覆盖率（%）')
    ax.set_title('区间校准曲线',loc='left',pad=15,weight='bold')
    ax.grid(color=line,lw=.75)
    ax=axs[1]
    for m,col,l in zip(names,colors,labels):
        x=rows[m,'all']['width90']*1000
        y=rows[m,'all']['coverage90']*100
        ax.scatter(x,y,color=col,s=94,zorder=5)
        ax.annotate(l,(x,y),xytext=(9 if x<45 else -9,3 if y<85 else -15),textcoords='offset points',ha='left' if x<45 else 'right',color=col,weight='bold')
    ax.axhline(90,color=light,ls='--',lw=1.2)
    ax.set(xlim=(-1.5,57),ylim=(-3,103),xlabel='平均区间宽度 × 1000',ylabel='实际覆盖率（%）')
    ax.set_title('90% 区间的宽度与覆盖率',loc='left',weight='bold',pad=15)
    ax.grid(color=line,lw=.75)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.055),frameon=False,ncol=5)
    save(fig,'calibration')
def gridplot():
    rows={(r['method'],int(r['combo'])):r for r in read('by_combo') if r['domain']=='all'}
    fig,axs=plt.subplots(2,1,figsize=(13.4,8.2))
    fig.subplots_adjust(left=.144,right=.959,top=.782,bottom=.134,hspace=.58)
    title(fig,'从参数网格看精度与覆盖率','Burgers–KdV   /   每列对应一组 (ε, δ)   /   每组 100 条测试轨迹，重复 4 次',
          '独立生成初值  ·  上图蓝色越深表示误差越小。下图白色对应 90% 目标，蓝色表示覆盖不足，橙色表示覆盖过高。')
    xl=[f"{rows['sgHMC',i]['eps']:.2f}, {rows['sgHMC',i]['delta']:.4f}" for i in range(1,10)]
    import matplotlib.colors as mc
    for ax,key,ttl in zip(axs,['relL2','coverage90'],['平均相对 L² 误差（%）','90% 区间实际覆盖率（%）']):
        mat=np.array([[rows[m,i][key] for i in range(1,10)] for m in names])*100
        if key=='relL2':cmap=LinearSegmentedColormap.from_list('err',['#075c92','#7ab9d6','#f1f6fa']);norm=mc.Normalize(mat.min(),mat.max())
        else:cmap=LinearSegmentedColormap.from_list('cov',['#174d79','#f6f8fa','#dc712e']);norm=mc.TwoSlopeNorm(90,0,100)
        ax.imshow(mat,aspect='auto',cmap=cmap,norm=norm)
        for (i,k),v in np.ndenumerate(mat):
            rgb=cmap(norm(v))[:3]
            ax.text(k,i,f'{v:.2f}',ha='center',va='center',color='white' if np.dot(rgb,[.299,.587,.114])<.57 else dark,fontsize=10.6)
        ax.set_yticks(range(5),labels)
        ax.set_xticks(range(9),xl,fontsize=9)
        ax.set_title(ttl,loc='left',weight='bold',pad=11)
        for k in [2.5,5.5]:ax.axvline(k,color='white',lw=3)
    save(fig,'parameters')
if __name__=='__main__':
    comparison();panels(True);panels(False);calibration();gridplot()
