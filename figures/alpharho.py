import os
RES=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results')+os.sep
import csv, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
K=RES
u=[x for x in csv.DictReader(open(K+'rev_main_v2_units.csv')) if x['method']=='fica' and x['n_calib']=='8' and x['calib_seed']=='0' and x['arch'] in('resnet18','vgg16')]
BLUE,ORANGE,INK,MUTED='#257de0','#f47230','#191919','#666666'
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6})
fig,ax=plt.subplots(figsize=(4.6,3.2))
xs=np.linspace(0.1,0.95,300)
for C,ls in ((64,(0,(1,1.5))),(512,(0,(4,2)))):
    ax.plot(xs,1/(1+np.exp(-math.log(C)*(xs-0.5))),color=MUTED,lw=0.9,ls=ls,zorder=1)
ax.annotate('C = 512',(0.86,0.905),fontsize=7,color=MUTED,ha='right',va='bottom')
ax.annotate('C = 64',(0.90,0.80),fontsize=7,color=MUTED,ha='left',va='top')
ax.axhline(0.5,color=INK,lw=0.6,zorder=1); ax.annotate(r'$\tau_{\min}=0.50$',(0.11,0.51),fontsize=7,color=INK,va='bottom')
m=[x for x in u if int(x['Cp'])<int(x['C'])]; n=[x for x in u if int(x['Cp'])==int(x['C'])]
ax.scatter([float(x['rho']) for x in n],[float(x['alpha']) for x in n],s=16,marker='o',facecolors='white',edgecolors=BLUE,linewidths=0.9,zorder=3,label=f'Unit left unchanged (n = {len(n)})')
ax.scatter([float(x['rho']) for x in m],[float(x['alpha']) for x in m],s=24,marker='^',color=ORANGE,edgecolors='white',linewidths=0.6,zorder=4,label=f'Unit with merged filters (n = {len(m)})')
ax.set_xlabel(r'Spectral redundancy $\rho$',color=INK); ax.set_ylabel(r'Similarity weight $\alpha$',color=INK)
ax.set_xlim(0.1,0.95); ax.set_ylim(0.05,1.0)
ax.grid(True,color='#e6e6e6',lw=0.5,zorder=0); ax.set_axisbelow(True)
for s in ('top','right'): ax.spines[s].set_visible(False)
ax.tick_params(length=2.5,width=0.5,colors=INK)
ax.legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(0.0,1.0),handletextpad=0.3)
fig.tight_layout(); fig.savefig('fig_alpha_rho_v2.pdf'); fig.savefig('fig_alpha_rho_v2.png',dpi=160)
print(len(u),len(m),len(n))
v=[x for x in u if x['dataset']=='cifar10' and x['arch']=='vgg16' and x['seed']=='0']
for x in v: print(x['unit'],x['C'],x['rho'],x['alpha'],x['beta'],x['tau_unclamped'],x['tau_final'],x['Cp'],'%.1f'%(100*int(x['Cp'])/int(x['C'])),x['binding'],x['relax_iters'])
b=[float(x['beta']) for x in u]; print('beta min max',min(b),max(b))
