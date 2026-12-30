from draw import *
from collect import dump
from matplotlib.colors import TwoSlopeNorm,Normalize
data=rows('by_combo')
groups=[]
for p in P:
    for m in ['fixed','sgHMC']:
        for e in [.01,.02,.03]:
            a=[v for v in data if v['noise_pct']==p and v['method']==m and v['domain']=='all' and v['epsilon']==e]
            assert len(a)==3
            groups.append([p,m,e,*[np.mean([r[k] for r in a]) for k in ['relL2','coverage90','width90','IS90']]])
dump('by_viscosity',['noise_pct','method','epsilon','relL2','coverage90','width90','IS90'],groups)
v={(p,m,e):r for p,m,e,*r in groups}
fig,axes=plt.subplots(2,2,figsize=(12.6,7.8))
fig.subplots_adjust(left=.121,right=.951,top=.773,bottom=.14,hspace=.60,wspace=.30)
headline(fig,'sgHMC 的放缩效果随扩散系数变化','全时域 [0, 2]    /    各行取三个色散系数的均值    /    各列为训练噪声强度',
  '上排白色对应 90% 目标，蓝色表示覆盖不足，橙色表示过度覆盖。下排颜色越深，区间评分越低。')
for i in [0,1]:
    for k,m in enumerate(['fixed','sgHMC']):
        ax=axes[i,k]
        mat=np.array([[v[p,m,e][1+2*i] for p in P] for e in [.01,.02,.03]])*(100 if i==0 else 1000)
        if i==0:
            norm=TwoSlopeNorm(90,60,100)
            cmap=LinearSegmentedColormap.from_list('cov',['#125381','#f4f8fb','#d86b26'])
        else:
            norm=Normalize(10,60)
            cmap=LinearSegmentedColormap.from_list('scr',['#075887','#86c3df','#f2f7fa'])
        ax.imshow(mat,aspect='auto',norm=norm,cmap=cmap)
        ax.set_title(('固定温度' if k==0 else '放缩温度')+'   /   '+('90% 区间覆盖率（%）' if i==0 else '区间评分 × 1000'),weight='bold')
        ax.set_xticks(range(4),[f'{p}%' for p in P]);ax.set_yticks(range(3),['ε = 0.01','ε = 0.02','ε = 0.03'])
        for (a,b),x in np.ndenumerate(mat):
            color='white' if np.dot(cmap(norm(x))[:3],[.299,.587,.114])<.56 else dark
            ax.text(b,a,f'{x:.2f}',ha='center',va='center',color=color,fontsize=12)
        for t in [.5,1.5]:ax.axhline(t,color='white',lw=1)
save(fig,'viscosity')
