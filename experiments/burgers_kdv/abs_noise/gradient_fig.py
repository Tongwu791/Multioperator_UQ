from figures import *
data=rows('gradient_check')
assert len(data)==216
fig,axes=plt.subplots(1,2,figsize=(12.8,6.3))
fig.subplots_adjust(left=.121,right=.954,top=.741,bottom=.21,wspace=.28)
headline(fig,'哪些损失项影响学生的采样方向','在 27 个含噪学生的训练终点分别评估 8 个小批次，共 216 次。所有梯度均在裁剪前计算。',
'左图已包含原损失权重，横轴采用对数刻度。右图按小批次计算范数之比，点为中位数，线段为第 10 至 90 百分位。')
ax=axes[0]
for i,k in enumerate(['IC','KD','PDE','noisy_data','t0_data']):
    y=np.array([r[k] for r in data]);x=np.median(y);lo,hi=np.quantile(y,[.1,.9])
    c=rust if k=='noisy_data' else blue
    ax.plot([lo,hi],[i,i],color=c,lw=2.8)
    ax.scatter(x,i,s=54,color=c,zorder=2)
    ax.annotate(f'{x:.3g}',(hi,i),xytext=(8,0),textcoords='offset points',va='center',color=c,fontsize=10.5)
ax.set_xscale('log');ax.set_xlim(.00004,220);ax.set_ylim(4.6,-.6)
ax.set_yticks(range(5),['初值约束','教师蒸馏','物理残差','含噪标签','零时刻标签'])
ax.set_title('各项梯度范数',weight='bold');ax.grid(axis='x',color=line,lw=.7)
ax=axes[1]
for i,p in enumerate(sigma[1:]):
    y=np.array([r['noisy_over_total']*100 for r in data if r['sigma']==p]);x=np.median(y);lo,hi=np.quantile(y,[.1,.9])
    ax.plot([lo,hi],[i,i],color=rust,lw=2.8);ax.scatter(x,i,s=55,color=rust,zorder=2)
    ax.annotate(f'{x:.3f}%',(x,i),xytext=(0,13),textcoords='offset points',ha='center',color=rust)
ax.set_ylim(2.62,-.65);ax.set_xlim(left=0);ax.set_yticks(range(3),['σ = 0.01','σ = 0.03','σ = 0.05'])
ax.grid(axis='x',color=line,lw=.7);ax.set_title('含噪标签梯度范数 / 联合梯度范数（%）',weight='bold')
save(fig,'gradient')
