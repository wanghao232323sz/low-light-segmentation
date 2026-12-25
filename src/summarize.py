"""Report every matched seed. No model selection or parameter tuning here."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from extend import ALL, SEEDS, folder
from transfer import OUT, common

def write(name,header,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows([header,*rows])

def fmt(x):
    return f'{np.mean(x):.2f} ± {np.std(x,ddof=1):.2f}'

def score(r):
    return [100*r['cam11'][str(k)]['miou'] for k in (1,1.5,2,2.5)]+[
        100*r['cam4']['2']['miou']]+[100*r['transfer']['normal'][k]['miou'] for k in keys]

keys=['DZ','BDD','low']
cols=['clean11','g1.5_11','g2_11','g2.5_11','g2_4','DZ4','BDD4','low4']
if __name__=='__main__':
    rec={(s,g):json.loads((OUT/f'{s}_{g}.json').read_text()) for s in SEEDS for g in ALL}
    rows=[]
    perclass=[]
    for (s,g),r in rec.items():
        h=json.loads((folder(s)/g/'history.json').read_text())
        assert len(h)==15 and r['epoch']==max(h,key=lambda z:z['score'])['epoch']
        rows.append([g,s,r['epoch'],r['params'],max(e['peak_MiB'] for e in h),
                    np.mean([e['train_s'] for e in h[1:]]),*score(r)])
        for k in keys:
            perclass.append([g,s,k,*np.multiply(100,r['transfer']['normal'][k]['iou'])])
    write('seeds.csv',['group','seed','epoch','params','peak_MiB','train_s',*cols],rows)
    write('classes.csv',['group','seed','data','road','sidewalk','building','sky'],perclass)
    a={g:np.array([score(rec[s,g]) for s in SEEDS]) for g in ALL}
    write('summary.csv',['group',*cols],[[g,*map(fmt,a[g].T)] for g in ALL])
    pairs=[('A6','A5'),('A6','A1'),('A6','A3'),('A5','A4'),('A4','A3'),('A1','A0'),('A3','A1'),('A2','A0')]
    deltas=[]
    for g,b in pairs:
        d=a[g]-a[b]
        for k,v in zip(cols,d.T):
            deltas.append([g+'-'+b,k,*v,v.mean(),v.std(ddof=1),sum(v>0)])
    write('paired.csv',['pair','metric',*SEEDS,'mean_pp','sd_pp','wins'],deltas)
    controls=[]
    for mode in ['normal','off','uniform','shuffle']:
        for key in keys:
            stats=[rec[s,'A6']['transfer'][mode][key] for s in SEEDS]
            values=np.array([100*r['miou'] for r in stats])
            controls.append([mode,key,*values,values.mean(),values.std(ddof=1),
                              *[np.mean([r['trace'][k] for r in stats]) for k in ['capped','gate','actual_change']]])
    write('mechanism.csv',['mode','data',*SEEDS,'mean_pct','sd_pp','clipped_fraction','gate','change'],controls)
    fig,axes=plt.subplots(1,3,figsize=(12.8,4.5),layout='constrained')
    for ax,k,title in zip(axes,[2,5,7],['CamVid · γ = 2 · 11 classes','Dark Zurich · 4 classes','BDD100K · dimmest 60 · 4 classes']):
        for i,g in enumerate(ALL):
            v=a[g][:,k]
            color='#137974' if i==6 else ('#38559a' if i in (1,5) else '#66727d')
            ax.errorbar(i,v.mean(),v.std(ddof=1),fmt='o',capsize=5,color=color,lw=2)
            ax.scatter(i+np.array([-.14,0,.14]),v,s=16,color=color,alpha=.55)
        ax.set_xticks(range(7),ALL)
        ax.set_title(title,loc='left',weight='bold',fontsize=11)
        ax.set_ylabel('mIoU (%)')
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Three matched training seeds   /   mean ± one sample standard deviation',fontsize=13)
    fig.savefig(OUT/'scores.png',dpi=160)
    plt.close(fig)

    # Never select examples by the most favorable seed. Show extrema and median of seed 42.
    x,y=[np.load(OUT/('BDD_'+t+'.npy'))[:60] for t in ('rgb','gt')]
    p,q=[np.load(OUT/(g+'_BDD.npy'))[:60] for g in ['A5','A6']]
    risk,budget,proposed,gate,demand=np.load(OUT/'trace_BDD.npy')[:60].transpose(1,0,2,3)
    from pilot import confusion, metrics
    def local(b,c):
        return np.mean([v for v in metrics(confusion(b,c,5))['iou'][:4] if v is not None])
    diffs=np.array([local(b,d)-local(b,c) for b,c,d in zip(y,p,q)])*100
    ids=[r['id'] for r in csv.DictReader(open('splits/bdd.csv'))][:60]
    write('examples.csv',['id','delta_pp'],list(zip(ids,diffs)))
    palette=np.array([[151,88,155],[60,90,225],[166,45,42],[110,200,230],[85,85,85],[0,0,0]],np.uint8)
    fig,axes=plt.subplots(3,5,figsize=(15,6.8))
    for j,i in enumerate(np.argsort(diffs)[[0,30,-1]]):
        for k,(ax,z) in enumerate(zip(axes[j],[x[i],y[i],p[i],q[i],proposed[i]-gate[i]])):
            if k==4:
                heat=ax.imshow(z,cmap='inferno',vmin=0,vmax=1,extent=(0,384,288,0),interpolation='nearest')
                ax.set_ylim(252,36)
            else:
                ax.imshow(z if k==0 else palette[np.where(z==255,5,z)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if not j:
                ax.set_title(['Input','Ground truth','A5','A6','Gate reduction'][k],weight='bold')
        axes[j,0].set_ylabel(f'{diffs[i]:+.1f} pp')
        axes[j,0].set_xlabel(ids[i],fontsize=8)
    fig.subplots_adjust(left=.04,right=.96,wspace=.035,hspace=.22,top=.94,bottom=.12)
    fig.colorbar(heat,cax=fig.add_axes([.97,.16,.008,.70]))
    fig.legend(handles=[Patch(color=c/255,label=t) for c,t in zip(palette,
               ['Road','Sidewalk','Building','Sky','Other','Ignore'])],loc='lower center',ncol=6,frameon=False)
    fig.savefig(OUT/'cases.png',dpi=150)
    plt.close(fig)
