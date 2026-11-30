"""Compute and render matrix diagnostics from the existing n=256 study inputs.

Supplementary accuracy diagnostics are separate from the timed solve campaign.
Every heatmap represents a computed matrix. No conceptual diagram is fabricated.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, SymLogNorm
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from nystrom_project.course_project import gaussian,select,SchurSystem
from nystrom_project.preconditioners import LowRankPreconditioner
OUT=ROOT/'results/course-project'
INK='#172B3A'; TEAL='#007F78'; ORANGE='#C56B28'; PURPLE='#7656A4'
SEQUENTIAL=LinearSegmentedColormap.from_list('kernel',['#F1F5F8','#789EBD','#203E5B'])
DIVERGING=LinearSegmentedColormap.from_list('signed',['#267A9D','#FFFFFF','#C56B28'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'text.color':INK,
    'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'figure.facecolor':'white'})


def save(fig,name):
    for axis in fig.axes:
        cb=getattr(axis,'_colorbar',None)
        if cb is not None and isinstance(cb.mappable.norm,SymLogNorm):
            power=int(np.floor(np.log10(cb.mappable.norm.vmax)))
            v=10.**power
            cb.set_ticks([-v,-v/10,0,v/10,v])
            cb.set_ticklabels([fr'$-10^{{{power}}}$',fr'$-10^{{{power-1}}}$','0',fr'$10^{{{power-1}}}$',fr'$10^{{{power}}}$'])
            cb.ax.minorticks_off()
    fig.savefig(OUT/f'matrix-{name}.pdf',bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'matrix-{name}.png',bbox_inches='tight',facecolor='white',dpi=180)
    plt.close(fig)


def heat(ax,M,title='',vmin=0,vmax=1,cmap=SEQUENTIAL):
    if vmin < 0:
        im=ax.imshow(M,cmap=cmap,norm=SymLogNorm(linthresh=vmax/1000,vmin=vmin,vmax=vmax,base=10),interpolation='nearest',rasterized=True)
    else:
        im=ax.imshow(M,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest',rasterized=True)
    ax.set_title(title,pad=12,fontsize=18);ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    return im


def main():
    cfg=json.loads((ROOT/'configs/course-project.json').read_text())
    old=json.loads((OUT/'spectra.json').read_text())
    records=[]; sources={}
    matrices={}
    for name in ['smooth','Concrete','Airfoil']:
        path=ROOT/'data/prepared'/cfg['datasets'][name]
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as d:X=d['X_train'][:256].copy();b=d['y_train'][:256].copy();bw=float(d['bandwidth'])
        K=gaussian(X,X,bw);knorm=linalg.eigvalsh(K)[-1]
        for m in [32,64,128]:
            I=select(K,m,'fps',0)
            for lam in [.001,1e-5]:
                A=K+lam*np.eye(len(K));p=LowRankPreconditioner.from_sketch(K[:,I],K[np.ix_(I,I)],lam)
                Kh=(p.basis*p.eigenvalues)@p.basis.T;E=K-Kh
                en=linalg.eigvalsh((E+E.T)/2)[-1]
                x=linalg.cho_solve(linalg.cho_factor(A),b);xa=p.apply(b)
                xr=np.linalg.norm(b-A@x)/np.linalg.norm(b)
                relative_error=np.linalg.norm(xa-x)/np.linalg.norm(x)
                assert xr<1e-8
                assert relative_error<=en/lam*(1+1e-6)
                assert np.linalg.norm((b-A@xa)+E@xa)/np.linalg.norm(b)<1e-7
                records.append(dict(dataset=name,n=256,rank=m,selector='fps',selection_seed=0,
                    regularization=lam,relative_matrix_spectral_error=float(en/knorm),
                    relative_solution_error=float(relative_error),
                    original_relative_residual=float(np.linalg.norm(b-A@xa)/np.linalg.norm(b)),
                    residual_over_regularization=float(en/lam),reference_relative_residual=float(xr)))
                if name=='smooth' and m==64 and lam==1e-5:
                    matrices.update(X=X,b=b,K=K,A=A,I=I,Kh=Kh,E=E)
    K,A,I,Kh=[matrices[k] for k in ['K','A','I','Kh']];n=len(K);m=len(I);lam=1e-5
    # Ordering is only a display permutation: first principal-component score.
    X=matrices['X'];u,_,_=linalg.svd(X-X.mean(0),full_matrices=False);order=np.argsort(u[:,0])
    remaining=np.array([i for i in order if i not in set(I)])
    perm=np.r_[I,remaining];Kp=K[np.ix_(perm,perm)];Ap=A[np.ix_(perm,perm)]
    Cp=K[np.ix_(perm,I)];W=K[np.ix_(I,I)];Khatp=Kh[np.ix_(perm,perm)]
    C=Ap[:m,:m];B=Ap[:m,m:];D=Ap[m:,m:];correction=B.T@linalg.solve(C,B,assume_a='pos')
    S=D-correction;U=Ap.copy();U[m:,:m]=0;U[m:,m:]=S
    L=np.eye(n);L[m:,:m]=linalg.solve(C,B,assume_a='pos').T
    assert np.linalg.norm(Ap-L@U)/np.linalg.norm(Ap)<1e-12
    sp=next(r for r in old if r['dataset']=='smooth' and r['regularization']==lam and r['selector']=='fps' and r['rank']==m)
    eigS=linalg.eigvalsh(S)
    assert np.isclose(eigS[-1]/eigS[0],sp['kappa_S'],rtol=1e-6)
    # 1: visually almost identical matrices at the same absolute scale.
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained')
    for ax,M,title in zip(axes,[K[np.ix_(order,order)],Kh[np.ix_(order,order)]],[r'Kernel $K$',r'Rank-64 $\widehat K$']):im=heat(ax,M,title)
    cb=fig.colorbar(im,ax=axes,shrink=.75,pad=.04,ticks=[0,.5,1]);cb.set_label('Matrix entry')
    save(fig,'approximation')
    # 2: actual selected columns, core and full approximation.
    fig,axes=plt.subplots(1,4,figsize=(11.6,3.25),gridspec_kw={'width_ratios':[2.6,.8,1.1,2.6]},layout='constrained')
    for ax,M,title in zip(axes,[Kp,Cp,W,Khatp],[r'$K$ (selected first)',r'$K_{:,I}$',r'$K_{II}$',r'$\widehat K$']):im=heat(ax,M,title)
    axes[0].add_patch(Rectangle((-.5,-.5),m,n,fill=False,ec=PURPLE,lw=2.2))
    for ax,dim in zip(axes,[r'$256\times256$',r'$256\times64$',r'$64\times64$',r'$256\times256$']):ax.set_xlabel(dim,labelpad=8)
    fig.colorbar(im,ax=axes,shrink=.7,pad=.02,ticks=[0,.5,1]).set_label('Kernel entry')
    save(fig,'nystrom')
    # 3: numerical block elimination and the extracted reduced system.
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.4),layout='constrained')
    for ax,M,title in zip(axes,[Ap,U,S],[r'$A$ (selected first)','After elimination',r'Remaining system $S$']):
        if title.startswith('Remaining'):
            bound=float(np.max(np.abs(S)));im=heat(ax,M,title,-bound,bound,DIVERGING)
            q=len(S);pad=(n-q)/2
            im.set_extent((pad-.5,pad+q-.5,pad+q-.5,pad-.5))
            ax.set_xlim(-.5,n-.5);ax.set_ylim(n-.5,-.5)
            fig.colorbar(im,ax=ax,shrink=.68,pad=.02).set_label('Entry (signed log)')
        else:
            im=heat(ax,M,title,0,1+lam);ax.axhline(m-.5,color=PURPLE,lw=1.5);ax.axvline(m-.5,color=PURPLE,lw=1.5)
    for ax, names in [(axes[0], ['C','B',r'$B^T$','D']), (axes[1], ['C','B','0','S'])]:
        for (x,y),label in zip([(m/2,m/2),((m+n)/2,m/2),(m/2,(m+n)/2),((m+n)/2,(m+n)/2)],names):
            ax.text(x,y,label,ha='center',va='center',fontsize=18,color=INK,
                    bbox=dict(facecolor='white',alpha=.88,edgecolor='none',boxstyle='round,pad=.18'))
    axes[0].set_xlabel('256 variables');axes[1].set_xlabel('Lower-left block eliminated');axes[2].set_xlabel('192 variables')
    fig.colorbar(axes[0].images[0],ax=list(axes[:2]),shrink=.68,pad=.02,ticks=[0,.5,1]).set_label('Entry')
    save(fig,'elimination')
    # 4: the exact cancellation in the Schur complement, each matrix 192 square.
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.1),layout='constrained')
    for ax,M,title in zip(axes,[D,correction,S],[r'$D$',r'$B^T C^{-1}B$',r'$S=D-B^TC^{-1}B$']):
        if ax is axes[-1]:im=heat(ax,M,title,-bound,bound,DIVERGING)
        else:im=heat(ax,M,title,0,1+lam)
    fig.colorbar(axes[0].images[0],ax=list(axes[:2]),shrink=.72,pad=.02,ticks=[0,.5,1]).set_label('Entry')
    fig.colorbar(axes[-1].images[0],ax=axes[-1],shrink=.72,pad=.02).set_label('Residual entry (signed log)')
    save(fig,'residual')
    # 5: selection changes actual residual matrices, all with a shared color scale.
    selections=[]
    for rule in ['uniform','fps','rpcholesky']:
        inds=select(K,64,rule,0);rest=np.array([i for i in order if i not in set(inds)])
        cross=K[np.ix_(inds,rest)];core=K[np.ix_(inds,inds)]+lam*np.eye(64)
        residual=K[np.ix_(rest,rest)]-cross.T@linalg.solve(core,cross,assume_a='pos')
        r=next(r for r in old if r['dataset']=='smooth' and r['regularization']==lam and r['selector']==rule and r['rank']==64)
        selections.append((rule,residual,r))
    bound=max(np.abs(M).max() for _,M,_ in selections)
    fig,axes=plt.subplots(1,3,figsize=(10.3,3.35),layout='constrained')
    for ax,(rule,M,r),label in zip(axes,selections,['Uniform','Farthest point','RPCholesky']):
        im=heat(ax,M,label,-bound,bound,DIVERGING)
        ax.set_xlabel(f"Condition number {r['kappa_S']:,.0f}\n{r['schur_iterations']} CG iterations",fontsize=15)
    fig.colorbar(im,ax=axes,shrink=.75,pad=.025).set_label(r'$E_\lambda$ entry (signed log)')
    save(fig,'selection')
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.2),layout='constrained')
    heat(axes[0],Khatp,r'Low-rank approximation $\widehat K$')
    bnd=float(np.max(np.abs(S)));heat(axes[1],S,r'Reduced system $S$',-bnd,bnd,DIVERGING)
    axes[0].set_xlabel('Precondition the full system');axes[1].set_xlabel('Solve the remaining variables')
    save(fig,'summary')
    # 6: matrix approximation error vs solve error; same Khat under two shifts.
    fig,ax=plt.subplots(figsize=(6,3.5),layout='constrained')
    for reg,color,marker in [(.001,TEAL,'o'),(1e-5,ORANGE,'s')]:
        rs=[r for r in records if r['dataset']=='smooth' and r['regularization']==reg]
        ax.plot([r['relative_matrix_spectral_error'] for r in rs],[r['relative_solution_error'] for r in rs],color=color,marker=marker,lw=2,label=fr'$\lambda={reg:g}$')
        for r in rs:ax.annotate(f"m={r['rank']}",(r['relative_matrix_spectral_error'],r['relative_solution_error']),xytext=(5,7),textcoords='offset points',fontsize=10)
    ax.set(xscale='log',yscale='log',xlabel=r'Matrix error $\|K-\widehat K\|_2/\|K\|_2$',ylabel=r'Solution error $\|\widehat\alpha-\alpha\|_2/\|\alpha\|_2$')
    ax.legend(frameon=False);ax.margins(.2)
    save(fig,'accuracy')
    # 7: a matrix of complete-time ratios, all five full-size cases retained.
    summary=json.loads((OUT/'summary.json').read_text());lookup={(r['dataset'],r['regularization'],r['method'],r['selector'],r['rank']):r for r in summary['aggregates']}
    names=['smooth','random','mixed','Concrete','Airfoil'];ranks=[128,320,640]
    ratios=np.array([[lookup[(d,1e-5,'nystrom','fps',k)]['total_seconds']['median']/lookup[(d,1e-5,'schur','fps',k)]['total_seconds']['median'] for k in ranks] for d in names])
    cmap=LinearSegmentedColormap.from_list('relative_speed',[ORANGE,'#FAFAFA',TEAL])
    fig,ax=plt.subplots(figsize=(7.8,3.8),layout='constrained');im=ax.imshow(np.log2(ratios),vmin=-4,vmax=4,cmap=cmap,aspect='auto')
    for i in range(5):
        for j in range(3):ax.text(j,i,f'{ratios[i,j]:.2f}',ha='center',va='center',fontsize=18,fontweight='bold',color='white' if abs(np.log2(ratios[i,j]))>2.5 else INK)
    ax.set(xticks=range(3),xticklabels=ranks,yticks=range(5),yticklabels=[x.capitalize() for x in names],xlabel='Selected points m')
    ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',lw=3);ax.tick_params(which='minor',length=0)
    for spine in ax.spines.values():spine.set_visible(False)
    cb=fig.colorbar(im,ax=ax,pad=.045,ticks=[-4,-2,0,2,4]);cb.ax.set_yticklabels(['1/16','1/4','1','4','16']);cb.set_label('Nyström time / Schur time')
    save(fig,'time-ratios')
    provenance=dict(source='Existing first-256 diagnostic subsets; supplementary one-shot approximate solves, no new timed campaign.',records=records,
        display_order='First left singular vector of centered features; selected indices first where specified. Permutations affect display only.',
        selected_count=64,regularization=1e-5,source_hashes=sources,
        residual_color_scale='Symmetric log, linear within max_abs/1000; common max_abs across selector comparison. Original K heatmaps use a common linear 0..1 scale.',
        matrix_checks=dict(block_factorization_relative_error=float(np.linalg.norm(Ap-L@U)/np.linalg.norm(Ap)),schur_condition_number=float(eigS[-1]/eigS[0])),
        time_ratio='Ratio of median complete times, each a median of three seed means. Log2 color encoding.',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'matrix-diagnostics.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(OUT/'matrix-visual-data.npz',K=K,A=A,indices=I,display_permutation=perm,Khat=Kh,C=C,B=B,D=D,S=S,L=L,U=U)
    print('Computed 18 supplementary accuracy diagnostics and 8 matrix figures; timed records unchanged.')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
