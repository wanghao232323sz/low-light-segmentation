"""Audit all twelve model/seed combinations and summarize paired effects."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from eval_paired import MODELS, OUT, SEEDS, holdout
from paired import folder
from pilot import metrics,confusion

keys=['cam1','cam1.5','cam2','cam2.5','cam4','DZ','BDD','BDD_low','fresh','fresh_low']
comparisons=[('A9','A8'),('A8','PairCE'),('A9','PairCE'),('PairCE','A3'),('A8','A3'),('A9','A3')]

def save(name,header,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        csv.writer(f).writerows([header,*rows])

def audit():
    values={}
    rows=[]
    cls=[]
    refs={}
    for g in MODELS:
        scores=[]
        for s in SEEDS:
            r=json.loads((OUT/f'{s}_{g}.json').read_text())
            assert r['group']==g and r['seed']==s and r['params']==14354862
            root=folder(s)/g
            h=json.loads((root/'history.json').read_text())
            assert len(h)==(15 if g=='A3' else 6)
            assert r['epoch']==max(h,key=lambda v:v['score'])['epoch']
            for k in keys:
                z=r[k]
                m=np.asarray(z['matrix'])
                assert m.shape in [(5,5),(11,11)]
                y=m.sum(1)
                assert np.array_equal(y,refs.setdefault(k,y))
                tp=m.diagonal()
                iou=(tp/(m.sum(0)+y-tp))[:len(z['iou'])]
                np.testing.assert_allclose(iou,z['iou'])
                np.testing.assert_allclose(iou.mean(),z['miou'])
                if len(iou)==4:
                    cls.append([g,s,k,*list(iou*100)])
            sc=[100*r[k]['miou'] for k in keys]+[r['disagree']*100]
            scores.append(sc)
            rows.append([g,s,r['epoch'],*sc])
        values[g]=np.array(scores)
    names=keys+['disagree_pct']
    save('scores.csv',['group','seed','epoch',*names],rows)
    save('classes.csv',['group','seed','dataset','road','sidewalk','building','sky'],cls)
    save('summary.csv',['group',*names],[[g,*[f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' for v in a.T]] for g,a in values.items()])
    save('deltas.csv',['pair','data',*SEEDS,'mean','sd','positive_count'],
         [[g+'-'+b,k,*d,d.mean(),d.std(ddof=1),sum(d>0)] for g,b in comparisons
          for k,d in zip(names,(values[g]-values[b]).T)])
    print('PASS 12 models / 120 matrices')
    return values


def chart(v):
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),layout='constrained')
    for ax,(i,title) in zip(axes,[(2,'CamVid · γ = 2 · 11 classes'),(5,'Dark Zurich · 4 classes'),(9,'New BDD subset · dimmest 60')]):
        a=np.array([v[g][:,i] for g in MODELS])
        for j,c in enumerate(['#22538c','#ba5014','#067761']):
            ax.plot(range(4),a[:,j],'o-',color=c,lw=1.3,alpha=.8,label=str(SEEDS[j]))
        ax.plot(range(4),a.mean(1),'D--',color='#222831',label='Mean')
        ax.set_xticks(range(4),MODELS)
        ax.set_title(title,weight='bold',loc='left')
        ax.set_ylabel('mIoU (%)')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.25)
        ax.margins(x=.12,y=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=4,frameon=False)
    fig.savefig(OUT/'scores.png',dpi=170)
    plt.close(fig)


def cases():
    x,y=holdout()
    pred=[np.load(OUT/(g+'.npy')) for g in MODELS]
    def score(b,p):
        return np.mean([v for v in metrics(confusion(b,p,5))['iou'][:4] if v is not None])
    delta=np.array([100*(score(b,p)-score(b,q)) for b,p,q in zip(y,pred[-1],pred[-2])])
    ids=[r['id'] for r in csv.DictReader(open('splits/bdd_holdout.csv'))][:60]
    save('examples.csv',['id','A9-A8_pp'],list(zip(ids,delta)))
    colors=np.array([[151,88,155],[60,90,225],[166,45,42],[110,200,230],[85,85,85],[0,0,0]],np.uint8)
    fig,axes=plt.subplots(3,6,figsize=(16,6))
    for j,i in enumerate(np.argsort(delta)[[0,30,59]]):
        for k,(ax,a) in enumerate(zip(axes[j],[x[i],y[i]]+[p[i] for p in pred])):
            ax.imshow(a if k==0 else colors[np.where(a==255,5,a)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if j==0:
                ax.set_title(['Input','Ground truth',*MODELS][k],weight='bold')
        axes[j,0].set_ylabel(f'{delta[i]:+.1f} pp')
        axes[j,0].set_xlabel(ids[i],fontsize=9)
    fig.subplots_adjust(left=.04,right=.99,wspace=.025,hspace=.25,top=.935,bottom=.13)
    fig.legend(handles=[Patch(color=c/255,label=t) for c,t in zip(colors,['Road','Sidewalk','Building','Sky','Other','Ignore'])],loc='lower center',ncol=6,frameon=False)
    fig.savefig(OUT/'cases.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    chart(audit())
    cases()
