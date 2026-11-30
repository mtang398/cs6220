"""Figures from the saved c-67 trial; no solver or benchmark is executed."""
from pathlib import Path
import hashlib,json,csv
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/iterativecur/sparse-figures'; OUT.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'results/iterativecur/single-seed/c67-induced-matching-block250'
DATA=ROOT/'literature/IterativeCUR_code/src/matrix_generation/sparse_matrices/c-67.mat'
def source(name):
    archived=RUN/'raw'/name
    return archived if archived.exists() else RUN/'build/author/src'/name
CERT=source('candidate-certificate.mat'); RESULT=source('candidate-result.csv')
A=loadmat(DATA,simplify_cells=True)['Problem']['A'].tocsc()
info=loadmat(CERT,simplify_cells=True)['info']
I=np.asarray(info['selected_rows'],dtype=int)-1; J=np.asarray(info['selected_columns'],dtype=int)-1
with RESULT.open() as f: row=next(csv.DictReader(f))
actual=float(row['overall_accuracy']); target=float(info['relative_tolerance'])
navy='#183449'; teal='#15847E'; orange='#C87334'; light='#EDF3F5'; gray='#657582'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18,'axes.labelsize':19,'axes.titlesize':21,'xtick.labelsize':16,'ytick.labelsize':16,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB7BF','text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)
# Conceptual blocks: dimensions are schematic, not measured from c-67.
fig=plt.figure(figsize=(13,4.1)); ax=fig.add_axes([.01,.05,.98,.9]); ax.set(xlim=(0,13),ylim=(0,4));ax.axis('off')
def blocks(x,title,kind):
    y=.55; w=3.3; h=2.55; cut=1.0
    ax.text(x+w/2,3.55,title,ha='center',fontsize=24)
    cells=[(x,y+h-cut,cut,cut,'D'),(x+cut,y+h-cut,w-cut,cut,'F'),(x,y,cut,h-cut,'B'),(x+cut,y,w-cut,h-cut,r'$BD^{-1}F$' if kind=='cur' else ('H' if kind=='input' else r'$H-BD^{-1}F$'))]
    for xx,yy,ww,hh,label in cells:
        zero=kind=='residual' and label in ('D','F','B')
        color='white' if zero or label=='D' else ('#FAEADD' if kind=='residual' else '#E0EFED')
        ax.add_patch(Rectangle((xx,yy),ww,hh,facecolor=color,edgecolor='#A9BBC4',lw=1.2))
        if label=='D' and not zero:
            for t in np.linspace(.15,.85,7):
                ax.add_patch(Rectangle((xx+t-.045,yy+cut-t-.045),.09,.09,facecolor=navy,edgecolor='none'))
            ax.text(xx+.77,yy+.70,'D',fontsize=19,ha='center',bbox={'facecolor':'white','edgecolor':'none','pad':0})
        else: ax.text(xx+ww/2,yy+hh/2,'0' if zero else label,ha='center',va='center',fontsize=19 if kind=='residual' else 22,color=gray if zero else navy)
blocks(.25,r'$A$','input');blocks(4.55,r'$CUR$','cur');blocks(8.85,r'$A-CUR$','residual')
ax.text(4.03,1.8,r'$\longrightarrow$',ha='center',fontsize=28)
ax.text(8.3,1.8,r'$\longrightarrow$',ha='center',fontsize=28)
save(fig,'matrix-blocks')
# Actual structure: log-count aggregation is disclosed in axis subtitle/provenance.
coo=A.tocoo(); bins=256
hist,_,_=np.histogram2d(coo.row,coo.col,bins=bins,range=[[0,A.shape[0]],[0,A.shape[1]]])
fig,axs=plt.subplots(1,2,figsize=(12.2,4.7),gridspec_kw={'width_ratios':[1.12,1]},layout='constrained')
im=axs[0].imshow(np.ma.masked_equal(hist,0),origin='upper',extent=[0,A.shape[1]/1000,A.shape[0]/1000,0],cmap='GnBu',norm=LogNorm(vmin=1,vmax=hist.max()),interpolation='nearest')
axs[0].set(title='Input matrix',xlabel='Column index (thousands)',ylabel='Row index (thousands)')
cb=fig.colorbar(im,ax=axs[0],fraction=.045,pad=.035);cb.set_label('Nonzeros per bin',fontsize=16);cb.ax.tick_params(labelsize=13)
# All saved selected entries, no downsampling of the core.
W=A[I,:][:,J].tocoo(); assert W.nnz==len(I) and np.all(W.row==W.col)
axs[1].scatter(W.col+1,W.row+1,s=3,color=teal,linewidths=0,rasterized=True)
axs[1].set(xlim=(0,len(J)+1),ylim=(len(I)+1,0),aspect='equal',title=f'Selected core: {len(I):,} nonzeros',xlabel='Selected column order',ylabel='Selected row order',xticks=[1,750,1500],yticks=[1,750,1500])
for a in axs: a.spines[['top','right']].set_visible(True)
save(fig,'selected-structure')
# General rectangular certificate on each PREFIX of the saved selected set.
# Diagonal selected core makes selected row/column energy overlaps precisely d_j².
norm=float(info['matrix_frobenius_norm']); d=np.asarray(A[I,J]).ravel()
ce=np.asarray(A.power(2).sum(axis=0)).ravel()[J]; re=np.asarray(A.power(2).sum(axis=1)).ravel()[I]
b2=np.maximum(ce-d*d,0); f2=np.maximum(re-d*d,0)
# Compute off-pivot energies explicitly to avoid cancellation.
for k,(i,j) in enumerate(zip(I,J)):
    col=A[:,[j]].tocoo(); b2[k]=np.dot(col.data[col.row!=i],col.data[col.row!=i])
    rr=A[[i],:].tocoo(); f2[k]=np.dot(rr.data[rr.col!=j],rr.data[rr.col!=j])
remaining2=norm**2-np.cumsum(d*d+b2+f2)
correction=np.cumsum(np.sqrt(b2*f2)/np.abs(d))
bound=(np.sqrt(np.maximum(remaining2,0))+correction)/norm
assert np.isclose(correction[-1],float(info['correction_bound']),rtol=1e-10)
assert np.isclose(bound[-1],float(info['relative_error_bound']),rtol=1e-7)
# Final certificate uses the recorded directly recomputed remaining-block norm.
bound[-1]=float(info['relative_error_bound'])
history=np.asarray(info['history'])
x=history[:,0].astype(int)
assert np.allclose(bound[x-1],history[:,1],rtol=1e-6)
bound=history[:,1].copy()
bound[-1]=float(info['relative_error_bound'])
fig,ax=plt.subplots(figsize=(12.2,4.6),layout='constrained')
ax.axhspan(.0003,target,color='#EDF6F3',zorder=0)
ax.plot(x,bound,color=navy,lw=2.8,marker='o',ms=6,label='Computed error bound')
ax.axhline(target,color=teal,lw=1.8,ls=(0,(5,4)),label=r'Target $\varepsilon=0.01$')
ax.scatter([x[-1]],[bound[-1]],s=60,color=navy,zorder=5)
ax.scatter([x[-1]],[actual],s=100,marker='D',color=orange,edgecolor='white',lw=.8,zorder=5,label='Measured error at 1,500')
ax.set(yscale='log',ylim=(.0003,1.15),xlim=(0,1660),xlabel='Number of selected rows and columns',ylabel='Relative Frobenius error')
ax.grid(axis='y',which='major',color='#E4EAEE',lw=.8);ax.set_axisbelow(True)
ax.legend(loc='upper right',frameon=False,fontsize=17)
ax.annotate('0.00367',xy=(1500,bound[-1]),xytext=(1240,.0055),fontsize=17,ha='center',arrowprops={'arrowstyle':'-','color':gray,'lw':.9})
ax.annotate('0.000488',xy=(1500,actual),xytext=(1190,.00065),fontsize=17,ha='center',color=orange,arrowprops={'arrowstyle':'-','color':orange,'lw':.9})
save(fig,'error-bound')
np.savetxt(OUT/'error-bound.csv',np.c_[x,bound],delimiter=',',header='selected_count,relative_bound',comments='')
provenance={'sources':{str(p.relative_to(ROOT)) : hashlib.sha256(p.read_bytes()).hexdigest() for p in [DATA,CERT,RESULT]},'method':'block_induced_matching_cur','matrix-blocks':'Conceptual rectangular block schematic; block sizes and contents are not empirical. D is diagonal and nonsingular.','selected-structure':{'input':'All input nonzeros aggregated in a 256-by-256 equal-index grid, displayed as log counts; empty bins white.','core':'All saved selected-core nonzeros shown, indices in saved selection order; no sampling.','input_shape':list(A.shape),'input_nnz':int(A.nnz),'core_nnz':int(W.nnz),'row_column_sets_identical':bool(np.array_equal(I,J)),'selected_column_nnz':int(A[:,J].nnz),'selected_row_nnz':int(A[I,:].nnz)},'error-bound':{'prefixes':'Six recorded completed blocks: 250,500,750,1000,1250,1500; cross-checked against static selected-prefix energy identity. Lines connect block checks; no unrecorded stopping checks or solver runs.','bound':'(sqrt(||A||F²-sum(d²+b²+f²))+sum(sqrt(b²*f²)/abs(d)))/||A||F','final_bound':'Recorded certificate directly recomputed remaining-block norm overrides subtraction at final prefix.','measured_error':actual,'target':target,'uncertainty':'Single deterministic trial; no error bars or timing comparison.','floating_point':'The theoretical bound is exact-arithmetic; plotted evaluations are ordinary double precision.'}}
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(OUT)
