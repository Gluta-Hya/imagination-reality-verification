import numpy as np, mpmath as mp, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':11,
    'axes.edgecolor':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
    'text.color':'black','axes.linewidth':0.8,'savefig.dpi':300})
import os
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'')

# ---------- Figure 1: schematic ----------
fig,ax=plt.subplots(figsize=(6.6,3.3)); ax.set_xlim(0,10); ax.set_ylim(0,5.6); ax.axis('off')
def box(x,y,w,h,title,sub):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05,rounding_size=0.15',fc='white',ec='black',lw=1))
    ax.text(x+w/2,y+h*0.64,title,ha='center',va='center',fontsize=12)
    ax.text(x+w/2,y+h*0.28,sub,ha='center',va='center',fontsize=10.5)
box(0.2,2.0,2.3,1.3,'Reality',r'$R_x$')
box(3.85,2.0,2.3,1.3,'Memory',r'$M_t$')
box(7.5,2.0,2.3,1.3,'Render',r'$V_t = i(x;M_t)$')
def arr(p,q,style='-|>',ls='-',rad=0.0,lw=1.1):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle=style,mutation_scale=13,lw=lw,ls=ls,color='black',
        connectionstyle=f'arc3,rad={rad}'))
arr((2.55,2.65),(3.8,2.65),ls='--')
ax.text(3.17,2.95,'contact',ha='center',fontsize=10); ax.text(3.17,2.25,'(evidence)',ha='center',fontsize=9.5)
arr((6.2,2.65),(7.45,2.65))
ax.text(6.82,2.95,'render',ha='center',fontsize=10)
arr((8.65,3.4),(5.0,3.4),rad=0.35)
ax.text(6.85,5.25,'rehearsal without contact (echo)',ha='center',fontsize=10)
ax.text(6.85,4.85,r'$M_{t+1}=U(M_t,\zeta_t)$',ha='center',fontsize=10)
# bottom brackets
ax.text(5.0,1.35,r'state connectedness  $\mathcal{K}_{\mathrm{keadaan}}=\mathrm{MI}(V;R_x)$',ha='center',fontsize=10.5)
ax.text(5.0,0.75,r'process connectedness  $\mathcal{K}_{\mathrm{proses}}=\mathrm{MI}(V_{t_1};R_x\mid I_0)$',ha='center',fontsize=10.5)
ax.text(5.0,0.2,'echo:  $\\mathcal{K}_{\\mathrm{proses}}=0$',ha='center',fontsize=10.5)
fig.savefig(OUT+'fig1.png',bbox_inches='tight'); plt.close(fig)

# ---------- Figure 2: chained reproduction ----------
fig,axs=plt.subplots(1,2,figsize=(6.6,2.9))
m,zs,T=10.0,14.0,16
t=np.arange(T+1)
for Z0 in [2,6,18,22]:
    axs[0].plot(t,m+0.6**t*(Z0-m),color='black',lw=1)
rng=np.random.default_rng(3); Z=[22.0]
for _ in range(T): Z.append(0.6*Z[-1]+0.4*m+rng.normal(0,1.0))
axs[0].plot(t,Z,color='0.55',lw=0.9,marker='o',ms=2.5)
axs[0].hlines([m],0,T,color='black',ls=':',lw=1); axs[0].hlines([zs],0,T,color='black',ls='--',lw=1); axs[0].set_xlim(-0.5,T+2.2)
axs[0].text(T+0.3,m,r'$m$',ha='left',va='center'); axs[0].text(T+0.3,zs,r'$z^{*}$',ha='left',va='center')
axs[0].set_title(r'(a) $\gamma = 0.6$',fontsize=11); axs[0].set_xlabel('reproduction $t$'); axs[0].set_ylabel(r'$Z_t$')
for Z0 in [10.5,9.5]:
    axs[1].plot(t,m+1.15**t*(Z0-m),color='black',lw=1)
axs[1].hlines([m],0,T,color='black',ls=':',lw=1); axs[1].set_xlim(-0.5,T+2.2); axs[1].text(T+0.3,m,r'$m$',ha='left',va='center')
axs[1].set_title(r'(b) $\gamma = 1.15$',fontsize=11); axs[1].set_xlabel('reproduction $t$')
for a in axs:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+'fig2.png',bbox_inches='tight'); plt.close(fig)

# ---------- Figure 3: fidelity balance ----------
c=np.linspace(0.005,0.995,300); lam,b,mu=0.15,0.7,0.5
fexp=c/(c+lam*(1-c))
fpow=np.array([float(ci/(1-ci)*mp.polylog(b,1-ci)) for ci in c])
fpart=c*mu/(c*mu+lam*(1-c*mu))
fig,ax=plt.subplots(figsize=(5.4,3.3))
ax.plot(c,fexp,color='black',lw=1.2,label=r'exponential, $\lambda=0.15$')
ax.plot(c,fpart,color='black',lw=1.2,ls='--',label=r'exponential, partial recovery $\mu=0.5$')
ax.plot(c,fpow,color='0.45',lw=1.6,label=r'power law, $b=0.7$')
ax.set_xlabel(r'contact probability per cycle $c$'); ax.set_ylabel(r'$\overline{F}/\rho$')
ax.set_xlim(0,1); ax.set_ylim(0,1.02)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.legend(frameon=False,fontsize=9.5,loc='lower right')
fig.tight_layout(); fig.savefig(OUT+'fig3.png',bbox_inches='tight'); plt.close(fig)

# ---------- Figure 4: regular vs irregular schedule ----------
rho=0.8; phi=lambda u:(1.0+u)**(-b)
def traj(intervals,T):
    F=[]; 
    for J in intervals:
        F.extend(rho*phi(np.arange(J)))
        if len(F)>=T: break
    return np.array(F[:T])
T=60
reg=traj([5]*20,T)
rng=np.random.default_rng(11); geo=traj(rng.geometric(0.2,100),T)
f=lambda J: sum(phi(k) for k in range(J))
mreg=rho*f(5)/5; mgeo=float(rho*0.2*mp.polylog(b,0.8)/0.8); mtwo=rho*(f(1)+f(9))/10
fig,axs=plt.subplots(2,1,figsize=(6.2,3.8),sharex=True)
for a,y,mm,lab in [(axs[0],reg,mreg,'(a) regular, every 5 cycles'),(axs[1],geo,mgeo,'(b) irregular, geometric intervals with mean 5')]:
    a.step(np.arange(T),y,where='post',color='black',lw=0.9)
    a.axhline(mm,color='black',ls='--',lw=0.9)
    a.set_ylim(0,0.9); a.set_ylabel(r'$F_t$'); a.set_title(lab+f'; long-run mean {mm:.3f} (dashed)',fontsize=10.5,loc='left')
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
axs[1].set_xlabel('cycle $t$')
fig.tight_layout(); fig.savefig(OUT+'fig4.png',bbox_inches='tight'); plt.close(fig)
print('means', round(mreg,4), round(mgeo,4), round(mtwo,4))
