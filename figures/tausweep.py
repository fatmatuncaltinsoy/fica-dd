import os
RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results')+os.sep
import csv, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK,MUTED='#191919','#666666'
COL=['#257de0','#f47230','#00b894','#f2a600']
MK=['o','s','^','D']; LS=['-','--','-','--']
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6})
R=list(csv.DictReader(open(RES+'rev_extra_tausweep_summary.csv')))
S=[('cifar10','resnet18','CIFAR-10 / ResNet-18'),('cifar10','vgg16','CIFAR-10 / VGG-16'),
   ('cifar100','resnet18','CIFAR-100 / ResNet-18'),('cifar100','vgg16','CIFAR-100 / VGG-16')]
T=sorted({float(r['tau_min']) for r in R})
# seed-0 fine-tuned accuracy; 0.50 = main results (Table 4), control = ft_only seed 0
MAIN={('cifar10','resnet18'):(93.15,93.26),('cifar10','vgg16'):(91.88,91.93),
      ('cifar100','resnet18'):(73.18,73.74),('cifar100','vgg16'):(69.90,70.14)}
fig,axs=plt.subplots(1,3,figsize=(7.0,2.5))
for i,(ds,ar,name) in enumerate(S):
    red=[];pre=[];lo=[];hi=[];plo=[];phi=[]
    for t in T:
        sel=[r for r in R if r['dataset']==ds and r['arch']==ar and abs(float(r['tau_min'])-t)<1e-9]
        v=[float(r['red']) for r in sel]
        p=[100*(float(r['preFT_BN'])-float(r['baseline'])) for r in sel]
        red.append(np.mean(v)); lo.append(min(v)); hi.append(max(v)); pre.append(np.mean(p)); plo.append(min(p)); phi.append(max(p))
    kw=dict(color=COL[i],marker=MK[i],ls=LS[i],lw=1.3,ms=4.5,mec='white',mew=0.7,label=name,zorder=3)
    axs[0].fill_between(T,lo,hi,color=COL[i],alpha=0.12,lw=0,zorder=1)
    axs[0].plot(T,red,**kw)
    axs[1].fill_between(T,plo,phi,color=COL[i],alpha=0.12,lw=0,zorder=1)
    axs[1].plot(T,pre,**kw)
    fx=[];fy=[]
    f,c=MAIN[(ds,ar)]
    for t in T:
        if abs(t-0.5)<1e-9: fx.append(t); fy.append(f-c); continue
        sel=[r for r in R if r['dataset']==ds and r['arch']==ar and r['seed']=='0'
             and abs(float(r['tau_min'])-t)<1e-9 and r['ft']]
        if sel: fx.append(t); fy.append(100*float(sel[0]['ft'])-c)
    axs[2].plot(fx,fy,**kw)
titles=['(a) Parameter reduction (%)','(b) Accuracy before fine-tuning,\nchange vs. baseline (pp)','(c) Accuracy after fine-tuning,\nchange vs. control (pp), seed 0']
for ax,tt in zip(axs,titles):
    ax.axvline(0.5,color=MUTED,lw=0.7,ls=(0,(3,3)),zorder=0)
    ax.set_title(tt,fontsize=8,color=INK); ax.set_xlabel(r'$\tau_{\min}$',color=INK)
    ax.set_xticks([0.40,0.45,0.50,0.55,0.60])
    ax.grid(True,axis='y',color='#e6e6e6',lw=0.5,zorder=0); ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5,width=0.5,colors=INK)
axs[2].axhline(0,color=MUTED,lw=0.6,zorder=0)
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=4,frameon=False,fontsize=8,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0,1,0.88)); fig.savefig('fig_tausweep.pdf'); fig.savefig('fig_tausweep.png',dpi=160)
