import os
RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results')+os.sep
import csv, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
K=RES
u=[x for x in csv.DictReader(open(K+'rev_main_v2_units.csv')) if x['method']=='fica' and x['n_calib']=='8' and x['calib_seed']=='0']
e=[x for x in csv.DictReader(open(K+'rev_extra_units.csv')) if x['stage']=='lowdata' and x['method'].startswith('fica')]
def per(lst,ds,a):
    d=collections.OrderedDict()
    for x in lst:
        if x['dataset']==ds and x['arch']==a: d.setdefault(x['unit'],[]).append(float(x['rho']))
    return [st.mean(v) for v in d.values()]
INK,MUTED='#191919','#666666'
seq=['#0f4a96','#257de0','#519ced','#9dc8f7']; ORANGE='#f47230'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6})
fig,axs=plt.subplots(1,2,figsize=(6.6,2.7),sharey=True,gridspec_kw={'width_ratios':[8,12]})
sets=[('cifar10',u,'CIFAR-10, 100%'),('cifar10_25pct',e,'25%'),('cifar10_10pct',e,'10%'),('cifar10_05pct',e,'5%')]
mk=['o','s','^','v']
for ax,(a,name) in zip(axs,(('resnet18','ResNet-18'),('vgg16','VGG-16'))):
    ax.axhline(0.5,color=INK,lw=0.6,zorder=1)
    for (ds,lst,lab),c,m in zip(sets,seq,mk):
        y=per(lst,ds,a); ax.plot(range(1,len(y)+1),y,'-',marker=m,color=c,lw=1.3,ms=4.5,mec='white',mew=0.6,label=lab,zorder=3)
        print(a,ds,' '.join('%.2f'%v for v in y))
    y=per(u,'stl10',a); ax.plot(range(1,len(y)+1),y,'--',marker='D',color=ORANGE,lw=1.3,ms=4.5,mec='white',mew=0.6,label='STL-10',zorder=4)
    print(a,'stl',' '.join('%.2f'%v for v in y))
    ax.set_xticks(range(1,len(y)+1)); ax.set_title(name,fontsize=8,color=INK); ax.set_xlabel('Unit, from input to output',color=INK)
    ax.grid(True,axis='y',color='#e6e6e6',lw=0.5,zorder=0); ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5,width=0.5,colors=INK)
axs[0].set_ylabel(r'Spectral redundancy $\rho$',color=INK); axs[0].set_ylim(0.1,0.95)
axs[1].annotate(r'$\rho = 0.5$',(6.5,0.51),fontsize=7,color=INK,va='bottom',ha='center')
h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,loc='upper center',ncol=5,frameon=False,fontsize=8,bbox_to_anchor=(0.5,1.01),columnspacing=1.2,handletextpad=0.4)
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig('fig_lowdata_rho.pdf'); fig.savefig('fig_lowdata_rho.png',dpi=150)
