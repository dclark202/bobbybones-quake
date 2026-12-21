"""(3.1a, card 2.5; W-274) A draft for the owner's look: each map's places (game/places.py, 22 to 64) grouped into 6 to 10 areas, drawn over
each other. Nothing in the game or the network reads this; the rule goes into game/places.py with a test once the owner has settled it.

    .venv/bin/python docs/runs/3.1a/areas/draw_areas.py export DIR        # each map's points, items and table files: DIR/<map>.npz
    <a python with matplotlib> docs/runs/3.1a/areas/draw_areas.py draw DIR [map,map]      # <map>_areas.png and areas.json beside this file

The rule: starting from the places, the two groups that touch on foot and whose joined group is tightest are joined first (tightest: the
least mean seconds of way between two of its points, both ways halved, a way capped at CAP s), as long as that mean stays within F of the
map's own mean; then a group under LEAST of the map's points joins the touching group that stays tightest. One rule for every map."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
MAPS = "aerowalk battleforged bloodrun campgrounds cure furiousheights hektik lostworld sinister toxicity".split()
F, LEAST, CAP = 0.44, 0.05, 20.0


def export_one(name, out):
    sys.path.insert(0, ROOT)
    from tests.d30 import common as C
    C.setup()
    import duel_env_ffa as E
    import places as PL
    import settings
    import spot_facts as SF
    import ways_between as WB
    g = E.new_game(name, 1, 1)
    field = WB.game_field(g)
    key = WB.graph_key(field)
    pos = np.asarray(g.item_pos, np.float32)
    np.savez(out, nodes=np.asarray(field.nodes, np.float32), item_label=np.array([str(d[4]) for d in g.item_def]), item_pos=pos,
             item_point=np.asarray(field.locate(pos)), ways=os.path.join(settings.DATA, "ways_between", "{}_{}.npz".format(name, key)),
             places=os.path.join(settings.DATA, "places", "{}_{}_{}_{}.npz".format(name, key, SF.VERSION_KEY, PL.version_key())))


def load(folder, m):
    """-> the export, the places' file, the live points, each one's place, the places' count, their sizes, the mean seconds between the
    points of each two places, the seconds between every two points (both ways halved)"""
    z = np.load(os.path.join(folder, m + ".npz"))
    p = np.load(str(z["places"]))
    T = np.load(str(z["ways"]))["T"].astype(np.float64)
    idx = np.nonzero(p["of_point"] >= 0)[0]
    L = p["of_point"][idx]
    k = int(L.max()) + 1
    G = np.zeros((len(idx), k))
    G[np.arange(len(idx)), L] = 1
    n = G.sum(0)
    t = np.minimum(T[np.ix_(idx, idx)], CAP)
    t = .5 * (t + t.T)
    return z, p, idx, L, k, n, G.T @ t @ G / np.outer(n, n), t


def rule(D, n, adj, f=F, least=LEAST):
    """join touching groups, the join whose joined area is tightest (mean both-ways seconds) first, up to f x the map's own mean; then the
    slivers join the touching group that stays tightest"""
    W=D*np.outer(n,n); N=n.sum(); base=W.sum()/N**2; k=len(n); lab=np.arange(k); adj=adj.copy(); np.fill_diagonal(adj,False)
    def cost(a,b):
        u=a|b; return W[np.ix_(u,u)].sum()/n[u].sum()**2
    while True:
        best=None; gs=np.unique(lab)
        for i,g in enumerate(gs):
            for h in gs[i+1:]:
                a=lab==g;b=lab==h
                if adj[np.ix_(a,b)].any():
                    c=cost(a,b)
                    if best is None or c<best[0]: best=(c,g,h)
        if best is None or best[0]>f*base: break
        lab[lab==best[2]]=best[1]
    while True:
        gs=np.unique(lab); sz=[n[lab==g].sum()/N for g in gs]; i=int(np.argmin(sz))
        if sz[i]>=least or len(gs)==1: break
        g=gs[i]; a=lab==g; c=[(cost(a,lab==h),h) for h in gs if h!=g and adj[np.ix_(a,lab==h)].any()]
        lab[a]=min(c)[1]
    return np.unique(lab,return_inverse=True)[1],base

def draw(folder, maps):
    sys.path.insert(0, os.path.join(ROOT, "docs", "runs", "4.0", "places"))
    import draw_places as DP
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import Rectangle
    AREA=["#4e79a7","#f28e2b","#59a14f","#e15759","#b07aa1","#d4b106","#3bb5ad","#8c5a3c","#ff7fa8","#666666"]
    STY=dict(DP.ITEM_STYLE); STY.update(PG=("p","#aa00ff",110),GL=("h","#556b2f",110),SG=("P","#8b4513",110))
    NAME=dict(MH="mega",RA="red armor",YA="yellow armor",RL="rockets",RG="rail",LG="lightning",PG="plasma",GL="grenades",SG="shotgun")
    C=48.0; table={}
    for m in maps:
        z,p,idx,L,k,n,D,t=load(folder,m); lab,base=rule(D,n,p["adjacent"])
        X=z["nodes"][idx]; A=lab[L]
        items=[(l,q,int(p["of_point"][g])) for l,q,g in zip(z["item_label"],z["item_pos"],z["item_point"]) if l in STY]
        # letters by the area's place on the picture: top left first
        ord_=sorted(range(lab.max()+1),key=lambda a:(-round(X[A==a,1].mean()/400),X[A==a,0].mean())); new=np.empty(len(ord_),int); new[ord_]=range(len(ord_)); lab=new[lab]; A=lab[L]
        na=lab.max()+1
        # colours: neighbours differ
        lim=DP.bands(X,L); med=np.array([np.median(X[L==g,2]) for g in range(k)]); band=np.searchsorted(np.array(lim),med) if lim else np.zeros(k,int)
        nb=len(lim)+1; pc=DP.colours(L,X,k)
        lo=X[:,:2].min(0)-90; hi=X[:,:2].max(0)+90; asp=(hi[1]-lo[1])/(hi[0]-lo[0])
        cols=nb+1; w=8.2
        fig,axs=plt.subplots(1,cols,figsize=(w*cols,w*asp+1.5),squeeze=False); axs=axs[0]
        cen=X[:,:2]
        def cell(ax,pts,col,alpha,s,zo): ax.add_collection(PatchCollection([Rectangle((x-s/2,y-s/2),s,s) for x,y in pts],facecolor=col,edgecolor="none",alpha=alpha,zorder=zo))
        def outline(ax,sel):
            order=np.nonzero(sel)[0][np.argsort(X[sel,2],kind="stable")]; top={}
            for i in order: top[(round(X[i,0]/C*1),round(X[i,1]/C))]=(A[i],X[i,0],X[i,1])
            seg=[];
            for (cx,cy),(a,x,y) in top.items():
                for dx,dy in((1,0),(-1,0),(0,1),(0,-1)):
                    o=top.get((cx+dx,cy+dy))
                    if o is None or o[0]!=a:
                        ex,ey=x+dx*C/2,y+dy*C/2
                        seg.append(((((ex,y-C/2),(ex,y+C/2)) if dx else ((x-C/2,ey),(x+C/2,ey))),a))
            ax.add_collection(LineCollection([s for s,_ in seg],colors=[AREA[a%10] for _,a in seg],linewidths=3.2,zorder=4,capstyle="projecting"))
        def put_items(ax,ok):
            for l,q,g in items:
                if g<0 or not ok(g): continue
                mk,cc,sz=STY[l]; ax.scatter([q[0]],[q[1]],marker=mk,s=sz*1.1,c=cc,edgecolors="black",linewidths=1,zorder=7)
                ax.annotate(l,(q[0],q[1]),xytext=(8,8),textcoords="offset points",fontsize=11,fontweight="bold",zorder=8,bbox=dict(boxstyle="round,pad=.1",fc="#ffffe0",ec="none",alpha=.9))
        ax=axs[0]                                     # all floors, areas only
        for i in np.argsort(X[:,2],kind="stable"): ax.add_patch(Rectangle((X[i,0]-C/2,X[i,1]-C/2),C,C,fc=AREA[A[i]%10],ec="none",zorder=2))
        outl=np.ones(len(X),bool); put_items(ax,lambda g:True); ax.set_title(f"{m}: {na} areas, all floors (upper floors on top)",fontsize=14,fontweight="bold")
        axes=[(ax,None)]
        for b in range(nb):
            ax=axs[b+1]; inb=band[L]==b
            cell(ax,X[~inb,:2],"#e9e9e9",1,14,1)
            for a in range(na): cell(ax,X[inb&(A==a),:2],AREA[a%10],.38,C,2)
            for g in np.nonzero(band==b)[0]: cell(ax,X[L==g,:2],DP.PALETTE[pc[g]%16],1,22,3)
            outline(ax,inb); put_items(ax,lambda g:band[g]==b)
            for g in np.nonzero(band==b)[0]:
                q=z["nodes"][p["centre"][g]]; ax.text(q[0],q[1],str(g),fontsize=8.5,ha="center",va="center",zorder=6,bbox=dict(boxstyle="round,pad=.12",fc="white",ec="#555",lw=.5,alpha=.85))
            r="all heights" if nb==1 else ("lower floors" if b==0 else "upper floors" if b==nb-1 else "middle floors")
            ax.set_title(f"{k} places inside the areas: {r}",fontsize=14); axes.append((ax,b))
        for ax,b in axes:
            for a in range(na):
                sel=(A==a)&(True if b is None else band[L]==b)
                if sel.sum()<6: continue
                P=X[sel,:2]; c=P[np.argmin(np.abs(P-P.mean(0)).sum(1))]
                if b is None:                      # where the area is on top
                    pass
                ax.text(c[0],c[1]-(0 if b is None else 60),"ABCDEFGHIJKL"[a],fontsize=26 if b is None else 20,fontweight="bold",ha="center",va="center",color="white" ,zorder=9,path_effects=[pe.withStroke(linewidth=5,foreground=AREA[a%10] if b is not None else "black")])
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])
        txt=[];info={}
        for a in range(na):
            have=[NAME[l] for l,q,g in items if g>=0 and lab[g]==a]; info["ABCDEFGHIJKL"[a]]=dict(places=int((lab==a).sum()),share=float(n[lab==a].sum()/n.sum()),items=have,seconds=float(t[np.ix_(A==a,A==a)].mean()))
            cnt={h:have.count(h) for h in dict.fromkeys(have)}
            txt.append(f"{'ABCDEFGHIJKL'[a]}: "+(", ".join(h if c==1 else f"{c} {h}" for h,c in cnt.items()) or "no big item or weapon")+f" ({(lab==a).sum()} places)")
        half=(len(txt)+cols)//(cols+0) ; lines=[txt[i::max(1,-(-len(txt)//5))] for i in range(0)]
        per=5 if cols>3 else 4 if cols>2 else 3
        fig.text(.012,.012,"\n".join("      ".join(txt[i:i+per]) for i in range(0,len(txt),per)),fontsize=13,va="bottom")
        fig.tight_layout(rect=(0,(0.30*(-(-len(txt)//per))+.15)/(w*asp+1.5),1,1)); fig.savefig(os.path.join(HERE,m+"_areas.png"),dpi=80); plt.close(fig)
        table[m]=dict(areas=int(na),places=int(k),of_place=lab.tolist(),info=info,base=float(base))
        print(m,na,{a:(v["items"],round(v["share"],2),round(v["seconds"],1)) for a,v in info.items()})
    json.dump(table,open(os.path.join(HERE,"areas.json"),"w"),indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        export_one(*sys.argv[2:4])
    elif sys.argv[1] == "export":                 # one map a process, one after another
        os.makedirs(sys.argv[2], exist_ok=True)
        for m_ in MAPS:
            subprocess.run([sys.executable, os.path.abspath(__file__), "one", m_, os.path.join(sys.argv[2], m_ + ".npz")], cwd=ROOT, check=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        draw(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else MAPS)
