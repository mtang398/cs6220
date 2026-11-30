"""Presentation graphics from retained inputs and measurements; no solver calls."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullLocator
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/course-project'
INK='#19344B'; MUTED='#60717C'; TEAL='#007F78'; ORANGE='#BA6228'; PURPLE='#7656A4'; GRAY='#919CA5'
BW={'broad':r'$h=h_0$','narrow':r'$h=0.35h_0$'}
COL={'schur':TEAL,'nystrom':ORANGE,'direct':INK,'cg':GRAY}
NAMES={'schur':'Schur-CG','nystrom':'Nyström-PCG','direct':'Cholesky','cg':'CG'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':16,'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':'#C7D0D7','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','pdf.fonttype':42,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(OUT/f'explanation-{name}.{ext}',dpi=200)
 plt.close(fig)
def clean(ax):
 ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7);ax.yaxis.set_minor_locator(NullLocator())
def schematic():
 fig,ax=plt.subplots(figsize=(12.8,2.7));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,12.8),ylim=(0,2.7));ax.axis('off');return fig,ax
def rect(ax,x,y,w,h,label,face,edge=INK,fontsize=22):
 ax.add_patch(Rectangle((x,y),w,h,fc=face,ec=edge,lw=1.5));ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=fontsize,color=INK)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=20,lw=1.8,color=MUTED))
def main():
 summary=json.loads((OUT/'scaling/summary.json').read_text()); G={(r['case'],r['regime'],r['n'],r['method'],r['rank']):r for r in summary['groups']}
 inputs=np.load(OUT/'scaling/inputs.npz');X=inputs['X'][:128];X=X[np.argsort(X[:,0])];h0=float(inputs['bandwidth']);d2=((X[:,None,:]-X[None,:,:])**2).sum(-1)
 cmap=LinearSegmentedColormap.from_list('similarity',['#F4F8FB','#87AFC6','#193F60'])
 fig=plt.figure(figsize=(12.8,3.25));gs=fig.add_gridspec(1,4,width_ratios=[1.5,1,1,.055],left=.055,right=.95,bottom=.22,top=.87,wspace=.35)
 ax=fig.add_subplot(gs[0]);distance=np.linspace(0,2.5,250)
 for fac,col,ls in [(1,INK,'-'),(.35,PURPLE,'--')]:ax.plot(distance,np.exp(-distance**2/(2*fac**2)),color=col,lw=3,ls=ls,label=BW['broad' if fac==1 else 'narrow'])
 ax.set(xlabel=r'Distance / $h_0$',ylabel='Similarity',ylim=(0,1.03),xticks=[0,1,2],yticks=[0,.5,1]);ax.legend(frameon=False,fontsize=13,loc='upper right');clean(ax)
 for k,(fac,case) in enumerate([(1,'broad'),(.35,'narrow')],1):
  a=fig.add_subplot(gs[k]);im=a.imshow(np.exp(-d2/(2*(fac*h0)**2)),vmin=0,vmax=1,cmap=cmap,rasterized=True,interpolation='nearest');a.set(xticks=[],yticks=[],title=BW[case]);a.set_xlabel('Same 128 samples',fontsize=13)
 c=fig.colorbar(im,cax=fig.add_subplot(gs[3]),ticks=[0,.5,1]);c.set_label('Kernel entry',fontsize=13);c.ax.tick_params(labelsize=12)
 save(fig,'bandwidth')
 # Existing spectra, converted from K/n to K on the fixed 1024-point subset.
 spectra=json.loads((OUT/'scaling/spectra.json').read_text());lam=1024*(1e-3/2048)
 fig,ax=plt.subplots(figsize=(12.8,3.25));fig.subplots_adjust(left=.085,right=.96,bottom=.22,top=.88)
 for sp,col,ls in zip(spectra,[INK,PURPLE],['-','--']):
  vals=np.sort(np.array(sp['eigenvalues_normalized']))[::-1]*sp['n'];ax.plot(np.arange(1,len(vals)+1),np.where(vals>0,vals,np.nan),color=col,ls=ls,lw=2.7,label=BW[sp['case']])
 ax.axhspan(1e-8,lam,color='#EDF1F4',zorder=-1);ax.axhline(lam,color=MUTED,ls=':',lw=2)
 ax.text(1000,lam*1.9,r'Regularization $\lambda$',ha='right',fontsize=14,color=MUTED)
 ax.text(1000,2e-7,'Regularization dominates',ha='right',fontsize=13,color=MUTED)
 ax.set(yscale='log',ylim=(1e-8,1e3),xlim=(0,1024),xlabel='Eigenvalue index (largest first)',ylabel=r'Eigenvalue of $K$',xticks=[0,256,512,768,1024],yticks=[1e-8,1e-4,1,1e3]);clean(ax);ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=15)
 save(fig,'spectrum')
 # Matrix products: schematic dimensions, not a heatmap of invented values.
 fig,ax=schematic()
 items=[(.7,.45,.65,1.8,r'$K_{:,I}$','n × m'),(3.1,1.02,.65,.65,r'$K_{II}^{\dagger}$','m × m'),(5.3,1.02,1.8,.65,r'$K_{I,:}$','m × n'),(9.2,.45,1.8,1.8,r'$\widehat K$','n × n')]
 for x,y,w,h,label,dim in items:
  rect(ax,x,y,w,h,'','#EED9C9',ORANGE);ax.text(x+w/2,2.43,label,ha='center',va='center',fontsize=24);ax.text(x+w/2,.18,dim,ha='center',fontsize=15,color=MUTED)
 for x,op in [(2.15,'×'),(4.5,'×'),(8.15,'=')]:ax.text(x,1.35,op,fontsize=28,ha='center',va='center')
 ax.text(12,1.35,'rank\n≤ m',ha='center',va='center',fontsize=20,color=ORANGE)
 save(fig,'nystrom')
 fig,ax=schematic()
 # The selected block occupies one quarter of each axis in this schematic.
 x,y,w=1,.35,2.0;cut=.65
 rect(ax,x,y+ w-cut,cut,cut,'C','#ADD7D3',TEAL)
 rect(ax,x+cut,y+w-cut,w-cut,cut,'B','#E5F1F0',TEAL)
 rect(ax,x,y,cut,w-cut,r'$B^T$','#E5F1F0',TEAL)
 rect(ax,x+cut,y,w-cut,w-cut,'D','#F4F7F9')
 ax.text(2,2.52,r'$A$',ha='center',fontsize=24);ax.text(2,.1,'n variables',ha='center',fontsize=15,color=MUTED)
 arrow(ax,(3.55,1.35),(5.4,1.35));ax.text(4.5,1.75,'Factor C',ha='center',fontsize=16);ax.text(4.5,.83,'Eliminate',ha='center',fontsize=16)
 rect(ax,6,.67,1.35,1.35,'S','#ADD7D3',TEAL,fontsize=30);ax.text(6.68,.1,'n − m variables',ha='center',fontsize=15,color=MUTED)
 ax.text(9.9,1.72,r'$S=D-B^TC^{-1}B$',ha='center',fontsize=24)
 ax.text(9.9,.95,'CG on S → recover α',ha='center',fontsize=18,color=TEAL)
 save(fig,'schur')
 # Shared axis scales and redundant marker/style encodings for all size points.
 sizes=[1024,2048,4096,8192,16384]
 fig,axs=plt.subplots(1,2,figsize=(12.8,3.6),sharey=True);fig.subplots_adjust(left=.075,right=.98,bottom=.23,top=.78,wspace=.12)
 for ax,case in zip(axs,['broad','narrow']):
  for method,marker,ls in [('schur','o','-'),('nystrom','s','-'),('direct','D','--'),('cg','^',':')]:
   vals=[G[case,'primary',n,method,512 if method in ['schur','nystrom'] else 0] for n in sizes];means=np.array([v['total_seconds'] for v in vals]);lo=np.array([v['total_seconds_min'] for v in vals]);hi=np.array([v['total_seconds_max'] for v in vals])
   ax.errorbar(range(5),means,yerr=[means-lo,hi-means],label=NAMES[method],color=COL[method],marker=marker,ls=ls,lw=2.3,ms=6,capsize=3)
  ax.set(yscale='log',title=BW[case],xticks=range(5),xticklabels=[f'{n:,}' for n in sizes],xlabel='Number of samples n',ylim=(.02,220));ax.tick_params(axis='x',labelsize=13);clean(ax)
 axs[0].set_ylabel('Total runtime (s)');fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper center',fontsize=14,bbox_to_anchor=(.52,1.03));save(fig,'sizes')
 # Full selected-column sweep: convergence and total runtime on aligned axes.
 ms=[128,512,2048];fig,axs=plt.subplots(2,2,figsize=(12.8,3.85),sharex=True,sharey='row',gridspec_kw={'height_ratios':[1,1.45]})
 fig.subplots_adjust(left=.085,right=.98,bottom=.18,top=.81,hspace=.16,wspace=.12)
 for j,case in enumerate(['broad','narrow']):
  for method,marker in [('schur','o'),('nystrom','s')]:
   vals=[G[case,'primary',16384,method,m] for m in ms]
   for i,field in [(0,'iterations'),(1,'total_seconds')]:
    means=np.array([v[field] for v in vals]);lo=np.array([v[field+'_min'] for v in vals]);hi=np.array([v[field+'_max'] for v in vals]);axs[i,j].errorbar(range(3),means,yerr=[means-lo,hi-means],color=COL[method],marker=marker,lw=2.4,ms=7,capsize=3,label=NAMES[method]);axs[i,j].set_yscale('log');clean(axs[i,j])
  axs[0,j].set(title=BW[case],ylim=(1,1600),yticks=[1,10,100,1000])
  direct=G[case,'primary',16384,'direct',0];axs[1,j].axhline(direct['total_seconds'],ls='--',color=INK,lw=1.7,label='Cholesky')
  axs[1,j].set(xticks=range(3),xticklabels=['128','512','2,048'],xlabel='Selected columns m',ylim=(2,250),yticks=[10,100]);axs[1,j].xaxis.set_minor_locator(NullLocator())
 axs[0,0].set_ylabel('Iterations');axs[1,0].set_ylabel('Total time (s)');fig.legend(*axs[1,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=14,bbox_to_anchor=(.53,1.02));save(fig,'columns')
 fig,axs=plt.subplots(1,2,figsize=(12.8,2.2),sharex=True);fig.subplots_adjust(left=.10,right=.94,bottom=.28,top=.8,wspace=.28)
 for ax,method in zip(axs,['schur','nystrom']):
  for y,m in zip([1,0],[512,2048]):
   v=G['narrow','primary',16384,method,m];ax.barh(y,v['setup_seconds'],height=.5,color=INK,label='Setup' if y==1 else None);ax.barh(y,v['solve_seconds'],left=v['setup_seconds'],height=.5,color='#B8C6D0',label='Solve' if y==1 else None);ax.text(v['total_seconds']+.6,y,f"{v['total_seconds']:.2f} s",va='center',fontsize=14,fontweight='bold',color=COL[method])
  ax.set(yticks=[1,0],yticklabels=['m = 512','m = 2,048'],xlabel='Total runtime (s)',xlim=(0,34),xticks=[0,10,20,30],title=NAMES[method]);ax.tick_params(length=0,labelsize=14);ax.spines['left'].set_visible(False)
 fig.legend(*axs[0].get_legend_handles_labels(),ncol=2,loc='upper center',bbox_to_anchor=(.52,1.06),frameon=False,fontsize=14);save(fig,'cost')
 provenance={'sources':['scaling/inputs.npz','scaling/spectra.json','scaling/summary.json'],'matrices':'First 128 retained Gaussian inputs, sorted by first coordinate; both kernels share [0,1] color scale.','spectrum':'Retained eigenvalues of K/n multiplied by n=1024; nonpositive eigenvalues omitted on log axis.','sizes':'All five sizes at m=512, arithmetic means and min/max of two runs; equally spaced doubling of n.','columns':'All three counts at n=16384, both bandwidths, iterations and total runtime; equally spaced fourfold increase of m.','method_diagrams':'Schematic matrix dimensions and exact algebra; no invented matrix entries.','new_solver_runs':0}
 (OUT/'explanation-figures.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print('Rendered seven figures from existing data; no solver calls.')
if __name__=='__main__':main()
