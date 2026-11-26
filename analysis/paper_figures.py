"""Figures for the paper.

Figure 1 (study design) and Algorithm 1 are drawn without data. Figures 2, 4, 7 and 8 read the outputs
of the notebooks and of lab_field_shift.py and model_summary.py. Figures 5 and 6 are written by
feature_maps.py, Figures 3 and 10 by notebook 08, Figure 9 by notebook 03 and Figure S1 by notebook 09.

    python paper_figures.py --out /path/to/FAW_Transfer --figs figures
"""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def study_design(FIG):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.dpi': 300})

    W, H = 10.0, 6.4
    fig = plt.figure(figsize=(7.4, 4.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    COL = {k: ('white', 'black') for k in ['data', 'pre', 'model', 'eval', 'ctrl', 'expl']}

    def box(x, y, w, h, title, lines, kind, fs=6.6):
        fc, ec = COL[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0', fc=fc, ec=ec, lw=0.8))
        ax.text(x + 0.08, y + h - 0.1, title, fontsize=fs + 0.6, fontweight='bold', va='top', ha='left', color='black')
        ax.text(x + 0.08, y + h - 0.36, '\n'.join(lines), fontsize=fs, va='top', ha='left', color='black', linespacing=1.25)
        return (x, y, w, h)

    def arrow(p, q, style='-|>', ls='-', color='black', rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, lw=0.9, color=color, linestyle=ls,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))

    heads = [(0.1, 'Data'), (2.05, 'Pre-processing'), (4.0, 'Models'), (6.0, 'Evaluation'), (8.15, 'Explanation')]
    for x, t in heads: ax.text(x, H - 0.15, t, fontsize=8.5, fontweight='bold', va='top', color='black')

    # Data
    lab = box(0.1, 4.35, 1.8, 1.55, 'Lab recordings', ['Nairobi colony', 'Days 1–5 after emergence', 'Males and females', 'Train / test by session'], 'data')
    fld = box(0.1, 2.55, 1.8, 1.55, 'Field recordings', ['Embu traps, July 2026', '2 × 3 h with moths', '312 males, expert-', 'aged as day 3–4'], 'data')
    noi = box(0.1, 0.55, 1.8, 1.75, 'Moth-free trap rec.', ['3 h, no moth activity', 'Half 1: training noise', 'Half 2: test noise', '(never shared)'], 'data')
    # Pre-processing
    clip = box(2.05, 4.55, 1.8, 1.35, 'Clip extraction', ['Event detection', '14–188 Hz band,', 'median + 6 MAD', '5-s clips, 16 kHz mono'], 'pre')
    feat = box(2.05, 2.55, 1.8, 1.75, 'Features', ['Classic 25 (MFCC, full-', 'band); level-free 23;', 'physical 16 incl. SNR', 'proxy; stable 8; ± noise', 'subtraction'], 'pre')
    spec = box(2.05, 0.95, 1.8, 1.35, 'Spectrograms', ['Log-mel, 128 bands', '20–2000 Hz, 128 × 313', 'scaled 0–1 per clip'], 'pre')
    # Models
    cls = box(4.0, 4.35, 1.85, 1.55, 'Classic models', ['Random forest', 'XGBoost', 'on each feature set'], 'model')
    net = box(4.0, 2.25, 1.85, 1.85, 'Networks', ['CNN, ResNet18,', 'TinyCNN, MobileNetV3', '+ lightweight variants:', 'shift, PCEN, distillation,', 'attention transfer, AdaBN'], 'model')
    trn = box(4.0, 0.55, 1.85, 1.45, 'Training', ['Lab males, days 1–5', 'Clean or noise-trained', '(trap noise −5 to 20 dB)', '3 seeds'], 'model')
    # Evaluation
    e1 = box(6.0, 4.75, 2.0, 1.15, 'Laboratory', ['Lab test macro-F1', 'Added trap noise, 20 to −5 dB'], 'eval')
    e2 = box(6.0, 3.65, 2.0, 0.9, 'Field', ['Share of field moths', 'assigned to day 3–4'], 'eval')
    e3 = box(6.0, 2.15, 2.0, 1.3, 'Controls', ['Faint lab clips, day 1–2', 'Moth-free trap noise', '→ share assigned day 3–4'], 'ctrl')
    e4 = box(6.0, 0.55, 2.0, 1.4, 'Field-matched test', ['Lab clips mixed to field', 'SNR and noise floor', '(Algorithm 1), then 6–20 dB', '→ separation of day 3–4'], 'ctrl')
    # Explanation
    x1 = box(8.15, 4.35, 1.75, 1.55, 'Lab–field shift', ["Cliff's δ per feature", r'Age information $\eta^2_H$', '(Kruskal–Wallis)'], 'expl')
    x2 = box(8.15, 2.35, 1.75, 1.75, 'Network attention', ['Grad-CAM harmonic', 'enrichment', '→ reliability flag vs', 'model confidence'], 'expl')
    x3 = box(8.15, 0.55, 1.75, 1.55, 'Feature reliance', ['TreeSHAP for', 'XGBoost', 'vs lab–field shift'], 'expl')

    def R(b, f=0.5): return (b[0] + b[2], b[1] + b[3] * f)
    def L(b, f=0.5): return (b[0], b[1] + b[3] * f)
    arrow(R(lab), L(clip)); arrow(R(fld, 0.9), L(clip, 0.15))
    arrow((clip[0] + 0.9, clip[1]), (feat[0] + 0.9, feat[1] + feat[3]))
    arrow((feat[0] + 0.9, feat[1]), (spec[0] + 0.9, spec[1] + spec[3]))
    arrow(R(feat), L(cls, 0.4)); arrow(R(spec, 0.8), L(net, 0.2))
    arrow(R(noi, 0.18), L(trn, 0.2), ls='--', color='black')
    arrow((trn[0] + 0.9, trn[1] + trn[3]), (net[0] + 0.9, net[1]))
    arrow(R(cls), L(e1, 0.4)); arrow(R(net, 0.8), L(e2, 0.5)); arrow(R(net, 0.35), L(e3, 0.5)); arrow(R(net, 0.1), L(e4, 0.6), rad=0.1)
    arrow(R(e1, 0.5), L(x1, 0.6)); arrow(R(e3, 0.6), L(x2, 0.4)); arrow(R(e4, 0.5), L(x3, 0.5))
    arrow((noi[0] + noi[2] * 0.6, noi[1]), (e4[0] + 0.5, e4[1]), ls='--', color='black', rad=0.12)

    fig.savefig(f'{FIG}/Fig1_study_design.png'); plt.close(fig)



def algorithm(FIG):
    """Algorithm 1 in the style of LaTeX algorithm2e (ruled, vlined)."""
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'savefig.dpi': 300})
    K = lambda s: r'$\mathbf{' + s.replace(' ', r'\ ') + '}$'          # keyword
    # (indent, text, comment)
    L = [
        (0, K('Data') + r': laboratory clip $x$; field clips $\mathcal{F}$; held-out trap noise $\mathcal{N}$; target proxy $s_t$', None),
        (0, K('Result') + r': mixed clip $y$ and flag $r$ (target reached)', None),
        (0, r'$f \leftarrow$ random element of $\mathcal{F}$;', None),
        (0, r'$q \leftarrow \mathit{floor}(f)$;', '10th-percentile frame energy, 20-1000 Hz'),
        (0, r'$n \leftarrow$ random 5-s segment of $\mathcal{N}$;', None),
        (0, r'$a \leftarrow$ gain such that $\mathit{floor}(a\,n) = q$;', None),
        (0, K('if') + r' $\mathit{proxy}(x) \leq s_t + 0.5$ ' + K('then'), None),
        (1, r'$b \leftarrow$ gain such that $\mathit{floor}(b\,x) = q$;', 'clip already fainter than target'),
        (0, K('else'), None),
        (1, r'$(\ell, h) \leftarrow (-8, 4)$;', None),
        (1, K('for') + r' $i \leftarrow 1$ ' + K('to') + r' $30$ ' + K('do'), None),
        (2, r'$m \leftarrow (\ell + h)/2$;', None),
        (2, K('if') + r' $\mathit{proxy}(10^{m}x + a\,n) < s_t$ ' + K('then') + r' $\ell \leftarrow m$ ' + K('else') + r' $h \leftarrow m$;', None),
        (1, K('end'), None),
        (1, r'$b \leftarrow 10^{(\ell + h)/2}$;', 'bisection on the gain'),
        (0, K('end'), None),
        (0, r'$y \leftarrow b\,x + a\,n$;', None),
        (0, r'$r \leftarrow |\mathit{proxy}(y) - s_t| \leq 1$ dB;', None),
        (0, K('return') + r' $y, r$', None),
    ]
    blocks = [(6, 8, 0), (8, 15, 0), (10, 13, 1)]       # (opening line, closing line, indent) -> vertical rule
    W, lh, ind, x0 = 6.6, 0.215, 0.3, 0.12
    H = 0.62 + lh * len(L) + 0.12
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    yt = H - 0.06
    ax.plot([0.04, W - 0.04], [yt, yt], color='k', lw=1.2)
    ax.text(x0, yt - 0.19, r'$\mathbf{Algorithm\ 1}$: Field-matched mixing of one laboratory clip', fontsize=10.5, va='center')
    yr = yt - 0.38; ax.plot([0.04, W - 0.04], [yr, yr], color='k', lw=0.7)
    ys = []
    y = yr - 0.2
    for k, (lev, t, com) in enumerate(L):
        ax.text(x0 + ind * lev, y, t, fontsize=9.8, va='center')
        if com: ax.text(W - 0.12, y, '/* ' + com + ' */', fontsize=8.8, va='center', ha='right', family='monospace')
        ys.append(y); y -= lh
    for a, b, lev in blocks:                              # vertical line from below the opening keyword to the closing keyword
        xv = x0 + ind * lev + 0.07
        ax.plot([xv, xv], [ys[a] - 0.1, ys[b] + 0.1], color='k', lw=0.7)
        ax.plot([xv, xv + 0.08], [ys[b] + 0.1, ys[b] + 0.1], color='k', lw=0.7)
    yb = ys[-1] - 0.16; ax.plot([0.04, W - 0.04], [yb, yb], color='k', lw=1.2)
    fig.savefig(f'{FIG}/Algorithm1.png', bbox_inches='tight', pad_inches=0.02); plt.close(fig)



def data_figures(OUT, FIG):
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444','savefig.dpi':300})
    C={'blue':'#2a6fdb','orange':'#e3622c','green':'#1a9e77','purple':'#7b5ea7','grey':'#8a8a8a','gold':'#c9a227','dark':'#333333'}
    f=pd.read_csv(f'{OUT}/features.csv'); f=f[f.sex=='male'].copy()
    def grp(r):
        if r.domain=='field': return 'Field'
        return f"{'Train' if r.split=='train' else 'Test'} d{int(r.day)}"
    f['g']=f.apply(grp,axis=1)
    order=[f'Train d{d}' for d in range(1,6)]+[f'Test d{d}' for d in range(1,6)]+['Field']
    # ---- Fig 1
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
    for a,col,lab in [(ax[0],'snr_db','Signal-to-noise proxy (dB)'),(ax[1],'level_db','Recording level, 20–1000 Hz (dB)')]:
        data=[f.loc[f.g==g,col].values for g in order]
        bp=a.boxplot(data,widths=0.6,patch_artist=True,showfliers=False,medianprops=dict(color='black',lw=1.2))
        for i,b in enumerate(bp['boxes']):
            b.set_facecolor(C['orange'] if order[i]=='Field' else ('#bcd3f5' if order[i].startswith('Train') else '#e3e3e3')); b.set_edgecolor('#555')
        a.set_xticks(range(1,12)); a.set_xticklabels([o.replace('Train ','').replace('Test ','') if o!='Field' else 'Field' for o in order],fontsize=8)
        a.set_ylabel(lab); a.axvline(5.5,color='#bbb',lw=0.8); a.axvline(10.5,color='#bbb',lw=0.8)
        yl=a.get_ylim(); a.text(3,yl[1],'Lab training',ha='center',va='bottom',fontsize=8,color='#444'); a.text(8,yl[1],'Lab test',ha='center',va='bottom',fontsize=8,color='#444')
    ax[0].text(-0.16,1.06,'(a)',transform=ax[0].transAxes,fontweight='bold'); ax[1].text(-0.16,1.06,'(b)',transform=ax[1].transAxes,fontweight='bold')
    fig.tight_layout(); fig.savefig(f'{FIG}/Fig2_signal_quality.png'); plt.close()
    # ---- Fig 2
    t=pd.read_csv(f'{OUT}/analysis/lab_field_shift.csv')
    fig,a=plt.subplots(figsize=(6.2,4.2))
    for s,c,mk,lab in [('physical',C['green'],'o','Band-limited physical'),('classic',C['blue'],'s','Classic (MFCC and full-band)')]:
        d=t[t.set==s]; a.scatter(d.abs_delta,d.age_eta2H_lab,c=c,marker=mk,s=26,alpha=.85,label=lab,edgecolors='white',linewidths=.5)
    lab={'snr_db':'SNR proxy','level_db':'level','rms':'RMS','bandwidth':'bandwidth','rolloff':'rolloff','f0_acf_hz':'wingbeat f0 (ACF)','harmonic_frac':'harmonic share','centroid_20_1k':'centroid 20–1k Hz','flatness_20_1k':'flatness 20–1k Hz','bandfrac_lt20':'energy <20 Hz','mfcc_1':'MFCC-1'}
    off={'snr_db':(1.05,0.237),'level_db':(0.80,0.33),'rms':(0.76,0.50),'bandwidth':(1.05,0.47),'rolloff':(1.05,0.385),'bandfrac_lt20':(1.05,0.43),'f0_acf_hz':None,'harmonic_frac':None,'centroid_20_1k':None,'flatness_20_1k':None,'mfcc_1':None}
    near={'f0_acf_hz':(6,-3),'harmonic_frac':(6,-6),'centroid_20_1k':(6,2),'flatness_20_1k':(6,0),'mfcc_1':(6,2)}
    for k,v in lab.items():
        r=t[t.feature==k].iloc[0]
        if off[k] is None: a.annotate(v,(r.abs_delta,r.age_eta2H_lab),xytext=near[k],textcoords='offset points',fontsize=7.5,color='black')
        else: a.annotate(v,(r.abs_delta,r.age_eta2H_lab),xytext=off[k],textcoords='data',fontsize=7.5,color='black',va='center',arrowprops=dict(arrowstyle='-',color='#999',lw=0.6))
    for x in [0.147,0.33,0.474]: a.axvline(x,color='#ddd',lw=.8,zorder=0)
    a.text(0.07,0.01,'negligible',fontsize=7,color='black',ha='center'); a.text(0.74,0.01,'large shift',fontsize=7,color='black',ha='center')
    a.set_xlabel("Lab–field shift, |Cliff's δ| (lab day 3–4 vs field)"); a.set_ylabel('Age information in the lab, η²$_H$ (days 1–5)')
    a.set_xlim(0,1.3); a.set_xticks([0,0.2,0.4,0.6,0.8,1.0]); a.spines['bottom'].set_bounds(0,1.0); a.set_ylim(0,0.53); a.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(0.4,1.0),ncol=2)
    fig.tight_layout(); fig.savefig(f'{FIG}/Fig4_shift_vs_age_information.png'); plt.close()
    # ---- Fig 3
    S=pd.read_csv(f'{OUT}/analysis/model_summary.csv').set_index('model')
    sel=[('ResNet18_clean','ResNet18, clean'),('MobileNetV3_clean','MobileNetV3, clean'),('TinyCNN_clean','TinyCNN, clean'),('RF-classic25_clean','RF classic 25, clean'),
         ('ResNet18_aug','ResNet18, noise'),('MobileNetV3_aug','MobileNetV3, noise'),('XGB-classic23_aug','XGBoost level-free, noise'),('RF-stable8_aug','RF stable 8, noise'),('RF-classic25_aug','RF classic 25, noise'),('RF-classic23-dn_aug','RF level-free + denoised, noise')]
    fig,a=plt.subplots(figsize=(6.4,4.0))
    for i,(k,lbl) in enumerate(sel):
        r=S.loc[k]; y=len(sel)-1-i
        vals=[r.field_d34,r.faint_d12_d34,r.noise_only_d34]; a.plot([min(vals),max(vals)],[y,y],color='#ccc',lw=1.5,zorder=0)
        a.scatter(r.field_d34,y,s=46,color=C['orange'],zorder=3,label='Field moths (expert-aged day 3–4)' if i==0 else None)
        a.scatter(r.faint_d12_d34,y,s=40,color=C['blue'],marker='D',zorder=3,label='Faint lab clips, true day 1–2' if i==0 else None)
        a.scatter(r.noise_only_d34,y,s=46,color=C['grey'],marker='x',zorder=3,label='Moth-free trap noise' if i==0 else None)
    a.set_yticks(range(len(sel))); a.set_yticklabels([l for _,l in sel][::-1],fontsize=8)
    a.axhline(5.5,color='#ddd',lw=.8); a.set_xlim(-0.02,1.02); a.set_xlabel('Share of clips called day 3–4')
    fig.tight_layout(rect=(0,0,1,0.9)); fig.legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(0.55,1.0),ncol=3,handletextpad=0.2,columnspacing=0.8); fig.savefig(f'{FIG}/Fig7_controls.png'); plt.close()
    # ---- Fig 4
    xs=['3.4\n(field)','6','10','15','20','Clean\nlab']
    H=pd.read_csv(f'{OUT}/step6/H4_summary.csv').set_index('model')[['3.4','6','10','15','20','lab']]
    SEL={'ResNet18_aug':('ResNet18, noise-trained',C['blue'],'o','-'),'MobileNetV3_shift':('MobileNetV3 shift, noise-trained',C['purple'],'s','-'),
         'MobileNetV3_aug':('MobileNetV3, noise-trained',C['green'],'^','-'),'XGB-classic23_aug':('XGBoost level-free, noise-trained',C['orange'],'D','--'),
         'RF-classic23_aug':('RF level-free, noise-trained',C['gold'],'v','--'),'ResNet18_clean':('ResNet18, clean-trained',C['grey'],'o',':')}
    L={lab:(list(H.loc[k].values),c,mk,ls) for k,(lab,c,mk,ls) in SEL.items()}
    fig,a=plt.subplots(figsize=(6.4,3.6))
    a.axvspan(-0.3,0.3,color='#fbe3d6',zorder=0)
    for k,(v,c,mk,ls) in L.items(): a.plot(range(6),v,ls,marker=mk,color=c,lw=1.6,ms=5,label=k)
    a.set_xticks(range(6)); a.set_xticklabels(xs); a.set_xlabel('Signal-to-noise proxy of lab test clips (dB), trap noise at the field noise floor')
    a.set_ylabel('Separation of day 3–4\nfrom other days'); a.set_ylim(-0.05,0.8); a.axhline(0,color='#999',lw=.7)
    a.legend(frameon=False,fontsize=7.5,loc='lower right',ncol=1)
    fig.tight_layout(); fig.savefig(f'{FIG}/Fig8_snr_sweep.png'); plt.close()




if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--figs", default="figures")
    a = ap.parse_args(); os.makedirs(a.figs, exist_ok=True)
    study_design(a.figs); algorithm(a.figs); data_figures(a.out, a.figs)
    print("Figures written to", a.figs)
