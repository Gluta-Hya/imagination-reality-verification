"""Numerical verification of the imagination-reality framework.
Each check prints: status, name, theory value, simulated/computed value.
Results are also written to results.json for the appendix."""
import json, subprocess, sys, math
import numpy as np
import mpmath as mp
from scipy.signal import lfilter

rng = np.random.default_rng(20261214)
RES = []

def rec(name, theory, sim, tol, note=""):
    ok = abs(theory - sim) <= tol
    RES.append(dict(name=name, theory=float(theory), sim=float(sim), tol=tol, ok=bool(ok), note=note))
    print(f"{'OK   ' if ok else 'FAIL '} {name:58s} theory={theory: .5f}  sim={sim: .5f}  {note}")

def rec_bool(name, cond, detail):
    RES.append(dict(name=name, theory=None, sim=None, tol=None, ok=bool(cond), note=detail))
    print(f"{'OK   ' if cond else 'FAIL '} {name:58s} {detail}")

def Hb(e):
    e = np.clip(e, 1e-300, 1 - 1e-16)
    return -(e * np.log2(e) + (1 - e) * np.log2(1 - e))

def mi_joint(P):
    """mutual information (nats) of a 2D joint pmf"""
    P = np.asarray(P, float); P = P / P.sum()
    px = P.sum(1, keepdims=True); py = P.sum(0, keepdims=True)
    m = P > 0
    return float(np.sum(P[m] * np.log(P[m] / (px @ py)[m])))

def mi_samples(a, b):
    ua, ia = np.unique(a, return_inverse=True); ub, ib = np.unique(b, return_inverse=True)
    J = np.zeros((len(ua), len(ub))); np.add.at(J, (ia, ib), 1)
    return mi_joint(J)

def H_plugin(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())

print("=== 1. Repeated binary symmetric channel ===")
eps, n, N = 0.1, 5, 2_000_000
X = np.where(rng.random(N) < 0.7, 1, -1)              # non-uniform input on purpose
Y = X.copy()
for _ in range(n):
    Y = np.where(rng.random(N) < eps, -Y, Y)
rec("eps_n = (1-(1-2eps)^n)/2", (1 - (1 - 2*eps)**n) / 2, np.mean(X != Y), 0.001)
rec("E[XY] = (1-2eps)^n for non-uniform input", (1 - 2*eps)**n, np.mean(X*Y), 0.002)
eps_i = np.array([0.05, 0.12, 0.2, 0.08])
Y = X.copy()
for e in eps_i:
    Y = np.where(rng.random(N) < e, -Y, Y)
rec("heterogeneous steps: E[XY] = prod(1-2eps_i)", np.prod(1 - 2*eps_i), np.mean(X*Y), 0.002)
Xu = np.where(rng.random(N) < 0.5, 1, -1); Yu = Xu.copy()
for _ in range(n):
    Yu = np.where(rng.random(N) < eps, -Yu, Yu)
en = (1 - (1 - 2*eps)**n) / 2
rec("uniform input: MI = 1 - Hb(eps_n) bits", 1 - Hb(en), mi_samples(Xu, Yu) / np.log(2), 0.003)
rhos = np.linspace(0, 1, 201); mis = 1 - Hb((1 - rhos) / 2)
rec_bool("MI increasing in rho on [0,1]", np.all(np.diff(mis) > 0), "checked on 201-point grid")
rho_d = (1 - 2*0.07)**6.0
rec("d_ef = log rho / log(1-2eps) recovers d", 6.0, math.log(rho_d) / math.log(1 - 2*0.07), 1e-12)

print("=== 2. Information inequalities on random discrete distributions ===")
viol_dpi = viol_rev = viol_gibbs = 0
for _ in range(2000):
    kx, ky, kz = rng.integers(2, 5, 3)
    px = rng.dirichlet(np.ones(kx)); A = rng.dirichlet(np.ones(ky), kx); B = rng.dirichlet(np.ones(kz), ky)
    Pxy = px[:, None] * A; Pxz = Pxy @ B; Pyz = Pxy.sum(0)[:, None] * B
    if mi_joint(Pxz) > mi_joint(Pxy) + 1e-12: viol_dpi += 1
    # reversed chain Z -> Y -> X: MI(Z;X) <= MI(Z;Y)
    if mi_joint(Pxz) > mi_joint(Pyz) + 1e-12: viol_rev += 1
    if mi_joint(Pxy) < -1e-12: viol_gibbs += 1
rec_bool("DPI MI(X;Z) <= MI(X;Y) for X->Y->Z", viol_dpi == 0, f"violations {viol_dpi}/2000")
rec_bool("reversed chain MI(Z;X) <= MI(Z;Y)", viol_rev == 0, f"violations {viol_rev}/2000")
rec_bool("Gibbs MI >= 0", viol_gibbs == 0, f"violations {viol_gibbs}/2000")

print("=== 3. Copying model ===")
pv = np.array([0.5, 0.3, 0.2]); kap = 0.4; T = 2_000_000
fresh = rng.choice(3, size=T, p=pv)
isfresh = rng.random(T) >= kap; isfresh[0] = True
idx = np.maximum.accumulate(np.where(isfresh, np.arange(T), 0))
V = fresh[idx]
rec("marginal Pr[V=0] stays p_0", pv[0], np.mean(V == 0), 0.002)
rec("P_ulang = kappa + (1-kappa) sum p^2", kap + (1 - kap)*np.sum(pv**2), np.mean(V[1:] == V[:-1]), 0.002)
for j in range(3):
    m = V[:-1] == j
    rec(f"S_0({j}) = (1-kappa)(1-p_{j})", (1 - kap)*(1 - pv[j]), np.mean(V[1:][m] != j), 0.002)
rec("mean S_0 = (1-kappa)(1-sum p^2)", (1 - kap)*(1 - np.sum(pv**2)), np.mean(V[1:] != V[:-1]), 0.002)
Pu = np.mean(V[1:] == V[:-1]); ph = np.bincount(V, minlength=3) / T
rec("moment estimator of kappa", kap, (Pu - np.sum(ph**2)) / (1 - np.sum(ph**2)), 0.003)
# expected number of fresh renders and variance-based effective size
nV, R = 10, 400_000
fr = rng.random((R, nV)) >= kap; fr[:, 0] = True
rec("n_ef = 1 + (n_V-1)(1-kappa) = E[# fresh renders]", 1 + (nV - 1)*(1 - kap), fr.sum(1).mean(), 0.01)
fresh = rng.choice(3, size=(R, nV), p=pv)
ii = np.maximum.accumulate(np.where(fr, np.arange(nV)[None, :], 0), axis=1)
VV = np.take_along_axis(fresh, ii, axis=1)
p0hat = (VV == 0).mean(1)
k = np.arange(1, nV)
var_exact = pv[0]*(1 - pv[0]) / nV**2 * (nV + 2*np.sum((nV - k) * kap**k))
rec("Var(p_hat_0) exact finite-n_V formula", var_exact, p0hat.var(), 2e-4)
ess_exact = pv[0]*(1 - pv[0]) / var_exact
print(f"      n_V=10, kappa=0.4: n_ef={1+(nV-1)*(1-kap):.3f}, variance-equivalent size={ess_exact:.3f}, "
      f"asymptotic n_V(1-k)/(1+k)={nV*(1-kap)/(1+kap):.3f}")
rec_bool("variance-equivalent size <= n_ef", ess_exact <= 1 + (nV - 1)*(1 - kap), f"{ess_exact:.3f} <= {1+(nV-1)*(1-kap):.3f}")
# plug-in entropy bias: downward, inflated under copying approximately by (1+k)/(1-k)
Htrue = -np.sum(pv*np.log(pv))
nV2 = 60
def ent_bias(kp, reps=60_000):
    f = rng.random((reps, nV2)) >= kp; f[:, 0] = True
    fd = rng.choice(3, size=(reps, nV2), p=pv)
    ii = np.maximum.accumulate(np.where(f, np.arange(nV2)[None, :], 0), axis=1)
    Vs = np.take_along_axis(fd, ii, axis=1)
    cnt = np.stack([(Vs == j).sum(1) for j in range(3)], 1) / nV2
    with np.errstate(divide="ignore", invalid="ignore"):
        Hs = -np.nansum(np.where(cnt > 0, cnt*np.log(cnt), 0), 1)
    return Hs.mean() - Htrue
b0, b4 = ent_bias(0.0), ent_bias(0.4)
rec_bool("plug-in entropy bias is negative (iid)", b0 < 0, f"bias={b0:.5f} (second-order approx {-(3-1)/(2*nV2):.5f})")
rec("bias ratio copying/iid ~ (1+k)/(1-k)", (1 + 0.4)/(1 - 0.4), b4 / b0, 0.25,
    "second-order approximation; finite-n deviation expected")
# permutation test of serial order: type I error and power
def perm_p(seq, B=199):
    obs = np.mean(seq[1:] == seq[:-1]); cnt = 0
    for _ in range(B):
        s = rng.permutation(seq)
        cnt += np.mean(s[1:] == s[:-1]) >= obs
    return (1 + cnt) / (1 + B)
rej0 = np.mean([perm_p(rng.choice(3, 30, p=pv)) <= 0.05 for _ in range(1000)])
rec_bool("permutation test size <= alpha under iid", rej0 <= 0.05 + 2*np.sqrt(0.05*0.95/1000),
         f"rejection rate {rej0:.3f} at alpha=0.05 (1000 datasets)")
def copy_seq(kp, n):
    f = rng.random(n) >= kp; f[0] = True
    fd = rng.choice(3, n, p=pv)
    return fd[np.maximum.accumulate(np.where(f, np.arange(n), 0))]
pw = np.mean([perm_p(copy_seq(0.5, 30)) <= 0.05 for _ in range(500)])
print(f"      power of the order test at kappa=0.5, n_V=30: {pw:.3f}")
# delta_H under the null: mean approx 0
dH = []
for _ in range(5000):
    s = rng.choice(3, 40, p=pv)
    dH.append(H_plugin(np.bincount(s[:20], minlength=3)) - H_plugin(np.bincount(s[20:], minlength=3)))
rec("E[delta_H] = 0 under the null (equal halves)", 0.0, np.mean(dH), 0.01)

print("=== 4. Entropy bounds, Hamming metric, fragility decomposition ===")
okH = True
for _ in range(5000):
    K = rng.integers(2, 8); p = rng.dirichlet(np.ones(K)*rng.uniform(0.1, 3))
    h = -np.sum(p[p > 0]*np.log(p[p > 0]))
    okH &= (-1e-12 <= h <= np.log(K) + 1e-12)
rec_bool("0 <= H <= log K", okH, "5000 random distributions")
okT = True
for _ in range(20000):
    nA = rng.integers(1, 6); dom = rng.integers(2, 5, nA)
    xs = [np.array([rng.integers(0, d) for d in dom]) for _ in range(3)]
    w = rng.uniform(0.1, 3, nA)
    d = lambda a, b: np.sum(w * (a != b))
    okT &= d(xs[0], xs[2]) <= d(xs[0], xs[1]) + d(xs[1], xs[2]) + 1e-12
rec_bool("weighted Hamming triangle inequality", okT, "20000 random triples")
okD = True
for _ in range(2000):
    dom = rng.integers(2, 6, rng.integers(1, 5))
    Hx = rng.uniform(0, 1.5)
    blocks = [rng.uniform(0, 1.5, d - 1) for d in dom]     # entropies of neighbours, block k
    allH = np.concatenate(blocks)
    frag = allH.mean() - Hx
    pi = (dom - 1) / np.sum(dom - 1)
    frag_k = np.array([b.mean() - Hx for b in blocks])
    okD &= abs(frag - np.sum(pi*frag_k)) < 1e-12
rec_bool("Rapuh = sum_k pi_k Rapuh^(k)", okD, "2000 random attribute structures")

print("=== 5. Vertex theorem for accuracy over mixtures ===")
okV = True
for _ in range(3000):
    nD = rng.integers(2, 6); C = rng.uniform(0.05, 1, nD); Bn = C * rng.uniform(0, 1, nD)
    A = Bn / C
    th = rng.dirichlet(np.ones(nD), 200)
    Am = (th @ Bn) / (th @ C)
    okV &= (Am.max() <= A.max() + 1e-12) and (Am.min() >= A.min() - 1e-12)
rec_bool("mixture accuracy stays within [min_j, max_j]", okV, "3000 random instances x 200 mixtures")

print("=== 6. Fidelity balance ===")
import os
HERE = os.path.dirname(os.path.abspath(__file__))
FID = os.path.join(HERE, "fid.exe" if os.name == "nt" else "fid")
if not os.path.exists(FID):   # compile the C helper on first run
    subprocess.run(["gcc", "-O3", "-o", FID, os.path.join(HERE, "fid.c"), "-lm"], check=True)
def fid(mode, c, par, mu, rho, T=4_000_000, seed=1):
    out = subprocess.run([FID, str(mode), str(c), str(par), str(mu), str(rho), str(T), str(seed)],
                         capture_output=True, text=True).stdout.split()
    return float(out[0]), int(out[1])
c, lam, rho, b = 0.2, 0.15, 0.8, 0.7
v, nan = fid(2, c, lam, 1, rho); rec("exponential, full recovery: c rho/(c+lam(1-c))", c*rho/(c + lam*(1 - c)), v, 0.003)
v, nan = fid(1, c, b, 1, rho); rec("power law, full recovery: rho c Li_b(1-c)/(1-c)",
                                  float(rho*c*mp.polylog(b, 1 - c)/(1 - c)), v, 0.003)
v1, nan1 = fid(0, c, lam, 0.5, rho); rec("exponential, partial (mu=0.5): c mu rho/(c mu+lam(1-c mu))",
                                        c*0.5*rho/(c*0.5 + lam*(1 - c*0.5)), v1, 0.003)
v2, nan2 = fid(0, 0.001, 0.15, 0.3, rho, T=20_000_000, seed=5)
rec("long gaps (c=0.001, mu=0.3): no underflow NaN", 0.001*0.3*rho/(0.001*0.3 + 0.15*(1 - 0.0003)), v2, 0.0005,
    f"NaN count {nan2}")
# general renewal-reward with non-geometric gaps J ~ Uniform{1..9}
phi = lambda u: (1.0 + u)**(-b)
Js = rng.integers(1, 10, 400_000)
cum = np.concatenate([[0], np.cumsum(phi(np.arange(0, 50)))])     # f(J) = cum[J]
Fbar_formula = rho * cum[Js].mean() / Js.mean()
# simulate the actual trajectory with these gaps
ages = np.concatenate([np.arange(j) for j in Js[:200_000]])
rec("renewal-reward, J~U{1..9}: rho E[f(J)]/E[J]", rho*np.mean([cum[j] for j in range(1, 10)])/5.0,
    rho*phi(ages).mean(), 0.003)
cs = np.linspace(0.01, 0.99, 99)
Fc = np.array([float(rho*cc*mp.polylog(b, 1 - cc)/(1 - cc)) for cc in cs])
rec_bool("power-law F_bar nondecreasing in c", np.all(np.diff(Fc) >= -1e-12), "99-point grid, b=0.7")
small = [float(rho*cc*mp.polylog(0.3, 1 - cc)/(1 - cc)) for cc in [1e-2, 1e-4, 1e-6, 1e-8]]
rec_bool("F_bar -> 0 as c -> 0 (b=0.3, slow decay)", small[-1] < small[0] and small[-1] < 0.01,
         "values " + ", ".join(f"{s:.4f}" for s in small))
rec_bool("F_bar <= rho", np.all(Fc <= rho + 1e-12), "grid")
# regular vs random schedules with the same integer mean 5
fJ = lambda j: cum[j]
reg = fJ(5) / 5
dists = {
    "geometric": rng.geometric(1/5, 500_000),
    "uniform{1..9}": rng.integers(1, 10, 500_000),
    "two-point{1,9}": np.where(rng.random(500_000) < 0.5, 1, 9),
    "1+Poisson(4)": 1 + rng.poisson(4, 500_000),
}
for nm, J in dists.items():
    J = J[J < 50]
    val = fJ(J).mean() / J.mean()
    rec_bool(f"regular >= random ({nm})", val <= reg + 1e-3, f"regular {rho*reg:.4f} vs random {rho*val:.4f}")
okJ = True
for _ in range(2000):
    phis = np.sort(rng.uniform(0, 1, 30))[::-1]; phis[0] = 1.0
    cumr = np.concatenate([[0], np.cumsum(phis)])
    supp = np.arange(1, 20); w = rng.dirichlet(np.ones(19)*0.3)
    mean = w @ supp
    val = (w @ cumr[supp]) / mean
    # concavity bound with linear interpolation at the (possibly non-integer) mean
    fl = int(np.floor(mean)); frac = mean - fl
    interp = cumr[fl] + frac*(cumr[fl + 1] - cumr[fl])
    okJ &= val <= interp/mean + 1e-12
rec_bool("Jensen on interpolated f for random nonincreasing phi", okJ, "2000 random phi and gap laws")

print("=== 7. Bayesian agent and update efficiency ===")
q, r = 0.7, 0.8
q1 = (1 - r)*q / ((1 - r)*q + r*(1 - q))
lo = math.log(q/(1 - q)) + math.log((1 - r)/r)
rec("log-odds update equals Bayes formula", q1, 1/(1 + math.exp(-lo)), 1e-12)
N = 2_000_000
Vt = rng.random(N) < q; Vt1 = rng.random(N) < q1
S = np.mean(~Vt1[Vt]); S0 = 1 - q
rec("probability-matching agent: Omega = 1", 1.0, (S - S0)/(q - q1), 0.01)
kp = 0.3      # copying unaffected by evidence: Omega with (1-kappa) scaling
cp = rng.random(N) < kp
Vt1c = np.where(cp, Vt, Vt1)
Sc = np.mean(~Vt1c[Vt]); S0c = (1 - kp)*(1 - q)
rec("with copying kappa=0.3: Omega_kappa = 1", 1.0, (Sc - S0c)/((1 - kp)*(q - q1)), 0.01)
qv = np.array([0.5, 0.3, 0.2]); like = np.array([0.2, 0.7, 0.5])     # Pr[e | answer j]
qn = qv*like / np.sum(qv*like)
V0 = rng.choice(3, N, p=qv); V1 = rng.choice(3, N, p=qn)
for j in [0]:
    Sj = np.mean(V1[V0 == j] != j)
    rec(f"multi-answer Omega({j}) = 1", 1.0, (Sj - (1 - qv[j]))/(qv[j] - qn[j]), 0.01)
# MAP agent: S_0 = 0
Vmap0 = np.full(N, q >= 0.5); Vmap1 = np.full(N, q >= 0.5)
rec("MAP agent without evidence: S_0 = 0", 0.0, np.mean(Vmap1[Vmap0] != Vmap0[Vmap0]), 1e-12)
# Laplace rule: predictive Pr[next report correct | n_benar of n_lapor] = (n_benar+1)/(n_lapor+2)
M, nl = 2_000_000, 6
rr = rng.random(M); nb = rng.binomial(nl, rr); nxt = rng.random(M) < rr
for kk in [0, 4, 6]:
    rec(f"r_hat = (n_benar+1)/(n_lapor+2), n_benar={kk}, n_lapor={nl}", (kk + 1)/(nl + 2), nxt[nb == kk].mean(), 0.004)

print("=== 8. Chained reproduction ===")
for g, m, ys in [(0.6, 10.0, 12.0), (-0.4, 5.0, 3.0), (0.9, -2.0, 0.0)]:
    Tn = 400_000
    xi = rng.normal(0, 1, Tn)
    Yt = np.empty(Tn + 1); Yt[0] = 30.0
    # Y_{t+1} = g Y_t + (1-g) m + xi_t  via a linear filter
    Yt[1:] = lfilter([1.0], [1.0, -g], (1 - g)*m + xi, zi=[g*Yt[0]])[0]
    A = np.vstack([Yt[:-1], np.ones(Tn)]).T
    sl, ic = np.linalg.lstsq(A, Yt[1:], rcond=None)[0]
    rec(f"OLS slope -> gamma (gamma={g})", g, sl, 0.01)
    rec(f"intercept/(1-slope) -> m (gamma={g})", m, ic/(1 - sl), 0.05)
g, m, ystar, Y0 = 0.7, 10.0, 12.0, 30.0
chains = np.full(200_000, Y0); okE = True
for t in range(1, 13):
    chains = g*chains + (1 - g)*m + rng.normal(0, 2, chains.size)
    okE &= abs((chains.mean() - ystar) - (g**t*(Y0 - m) + (m - ystar))) < 0.03
rec_bool("E[Z_t]-z* = gamma^t (Z_0-m) + (m-z*)", okE, "t = 1..12, 200000 chains")

print("=== 9. Stage-wise variance decomposition ===")
N = 2_000_000; sp, ss, sr = 1.0, 0.7, 0.5
e1 = rng.standard_t(6, N)*sp/np.sqrt(1.5); e2 = rng.uniform(-1, 1, N)*ss*np.sqrt(3); e3 = rng.normal(0, sr, N)
V1, V2, V3 = np.var(e1), np.var(e1 + e2), np.var(e1 + e2 + e3)
rec("sigma2_sim = Var_2 - Var_1 (non-Gaussian errors)", ss**2, V2 - V1, 0.01)
rec("sigma2_ren = Var_3 - Var_2", sr**2, V3 - V2, 0.01)

print("=== 10. Identification of mu and rho, attenuation ===")
mu, rho = 0.6, 0.85; n = 200_000
Fb = rng.uniform(0, 0.8, n); Fa = Fb + mu*(rho - Fb) + rng.normal(0, 0.02, n)
sl, ic = np.linalg.lstsq(np.vstack([Fb, np.ones(n)]).T, Fa, rcond=None)[0]
rec("mu = 1 - slope", mu, 1 - sl, 0.005); rec("rho = intercept / mu", rho, ic/(1 - sl), 0.005)
se = 0.15
W1 = Fb + rng.normal(0, se, n); W2 = Fb + rng.normal(0, se, n)      # two independent measurements
sl_obs = np.polyfit(W1, Fa, 1)[0]
rel_true = np.var(Fb)/(np.var(Fb) + se**2)
rec("attenuated slope = true slope x reliability", (1 - mu)*rel_true, sl_obs, 0.005)
rel_hat = np.corrcoef(W1, W2)[0, 1]
sl_corr = sl_obs/rel_hat; ic_corr = Fa.mean() - sl_corr*W1.mean()
rec("corrected mu from test-retest reliability", mu, 1 - sl_corr, 0.01)
rec("corrected rho", rho, ic_corr/(1 - sl_corr), 0.01)

print("=== 11. Randomisation theorem and within-subject design ===")
e = 0.1   # cancellation example (exact)
P = np.zeros((2, 2, 2))   # I0, R, V
for i0 in range(2):
    for r_ in range(2):
        v_main = r_ if i0 == 1 else 1 - r_
        P[i0, r_, v_main] += 0.25*(1 - e); P[i0, r_, 1 - v_main] += 0.25*e
mi_marg = mi_joint(P.sum(0).T)
mi_cond = sum(P[i0].sum()*mi_joint(P[i0].T) for i0 in range(2))
rec("cancellation example: MI(V;R_x) = 0", 0.0, mi_marg, 1e-12)
rec("cancellation example: MI(V;R_x|I_0) = (1-Hb(0.1)) ln 2 nats", (1 - Hb(0.1))*np.log(2), mi_cond, 1e-12)
viol = 0
for _ in range(3000):
    k0, kr, kv = rng.integers(2, 5, 3)
    p0 = rng.dirichlet(np.ones(k0)); pr = rng.dirichlet(np.ones(kr))
    PV = rng.dirichlet(np.ones(kv)*0.5, (k0, kr))
    J = p0[:, None, None]*pr[None, :, None]*PV          # R independent of I0
    a = mi_joint(J.sum(0).T)                              # MI(V;R)
    bcond = sum(J[i].sum()*mi_joint(J[i].T) for i in range(k0))
    viol += a > bcond + 1e-12
rec_bool("MI(V;R_x) <= MI(V;R_x|I_0) when R_x indep. I_0", viol == 0, f"violations {viol}/3000 (exact)")
viol = 0
for _ in range(1000):
    nP, k0 = 6, 3
    g_of_P = rng.integers(0, k0, nP); pP = rng.dirichlet(np.ones(nP))
    pr = rng.dirichlet(np.ones(2)); PV = rng.dirichlet(np.ones(3), (k0, 2))
    JP = np.array([pP[pp]*pr[:, None]*PV[g_of_P[pp]] for pp in range(nP)])   # P, R, V
    mi_P = sum(JP[pp].sum()*mi_joint(JP[pp].T) for pp in range(nP))
    J0 = np.zeros((k0, 2, 3))
    for pp in range(nP): J0[g_of_P[pp]] += JP[pp]
    mi_I = sum(J0[i].sum()*mi_joint(J0[i].T) for i in range(k0) if J0[i].sum() > 0)
    viol += abs(mi_P - mi_I) > 1e-10
rec_bool("within-subject: MI(V;R_x|P) = MI(V;R_x|I_0)", viol == 0, f"mismatches {viol}/1000 (exact)")

print("=== 12. Discriminability, net sensitivity, three-way decision ===")
Tg = rng.integers(0, 4, 500_000); Vn = rng.normal(Tg*0.5, 1 + 0.3*Tg)
mt = np.array([Vn[Tg == k].mean() for k in range(4)]); pt = np.bincount(Tg)/Tg.size
vb = np.sum(pt*(mt - Vn.mean())**2); vw = np.sum(pt*np.array([Vn[Tg == k].var() for k in range(4)]))
rec("law of total variance: Var = between + within", np.var(Vn), vb + vw, 1e-6)
okP = True
for _ in range(10000):
    S0_ = rng.uniform(0, 0.99); S_ = rng.uniform(0, 1); Psi = (S_ - S0_)/(1 - S0_)
    okP &= (-S0_/(1 - S0_) - 1e-12 <= Psi <= 1 + 1e-12)
rec_bool("-S_0/(1-S_0) <= Psi <= 1", okP, "10000 random pairs")
clash = 0
for _ in range(20000):
    est = rng.uniform(0, 1); Q = rng.uniform(0, 1); tau = rng.uniform(0, 1)
    up = max(est, Q)
    clash += (est > tau) and (up <= tau)
rec_bool("three-way decision: no clash with max-defined bound", clash == 0, f"clashes {clash}/20000")

print("=== 13. Multiplicativity of fidelity across stages ===")
N = 2_000_000
Xs = rng.exponential(1, N); Ys = 0.8*Xs + rng.uniform(-1, 1, N); Zs = -1.3*Ys + rng.standard_t(5, N)
c1 = np.corrcoef(Xs, Ys)[0, 1]; c2 = np.corrcoef(Ys, Zs)[0, 1]; c3 = np.corrcoef(Xs, Zs)[0, 1]
rec("linear channels, independent non-Gaussian noise: product rule", c1*c2, c3, 0.003)
Xb = np.where(rng.random(N) < 0.5, 1, -1)
Yb = np.where(rng.random(N) < 0.1, -Xb, Xb); Zb = np.where(rng.random(N) < 0.2, -Yb, Yb)
rec("binary symmetric cascade: product rule", np.mean(Xb*Yb)*np.mean(Yb*Zb), np.mean(Xb*Zb), 0.002)

print("=== 14. Echo signature under rehearsal without feedback ===")
# memory = Polya urn over the binary answer; initial urn depends on reality X (one perceptual contact)
N = 200_000
Xr = np.where(rng.random(N) < 0.5, 1, -1)
a = np.where(Xr == 1, 3.0, 2.0); bb = np.where(Xr == 1, 2.0, 3.0)     # pseudo-counts after contact
Fs, Hs = [], []
for t in range(41):
    q_ = a/(a + bb)
    Fs.append(np.mean(Xr*(2*q_ - 1)))                  # expected fidelity of the next render
    Hs.append(np.mean(Hb(q_)))                         # expected render entropy (bits)
    vr = rng.random(N) < q_                            # render, then store it (no feedback)
    a += vr; bb += ~vr
rec_bool("render entropy falls during rehearsal", Hs[-1] < Hs[0] - 0.05, f"H: {Hs[0]:.3f} -> {Hs[-1]:.3f} bits")
rec("fidelity does not rise (martingale)", Fs[0], Fs[-1], 0.006, f"F: {Fs[0]:.4f} -> {Fs[-1]:.4f}")

print("=== 15. Echo theorem: information about R_x cannot grow without contact ===")
N = 400_000
Rr = rng.integers(0, 4, N)
M = np.where(rng.random(N) < 0.8, Rr, rng.integers(0, 4, N))     # memory after one contact
mis = [mi_samples(Rr, M)]
M0 = M.copy()
for t in range(6):
    M = np.where(rng.random(N) < 0.85, M, rng.integers(0, 4, N))   # internal update, noise indep. of R
    mis.append(mi_samples(Rr, M))
rec_bool("MI(R_x;M_t) nonincreasing without contact", np.all(np.diff(mis) < 1e-3),
         "MI: " + " ".join(f"{v:.3f}" for v in mis))
Vt1 = np.where(rng.random(N) < 0.9, M, rng.integers(0, 4, N))
kp_ = sum(np.mean(M0 == k)*mi_samples(Vt1[M0 == k], Rr[M0 == k]) for k in range(4))
perm_base = np.mean([sum(np.mean(M0 == k)*mi_samples(Vt1[M0 == k], rng.permutation(Rr[M0 == k])) for k in range(4))
                     for _ in range(20)])
rec("K_proses = MI(V_t1;R_x|I_0) ~ 0 (bias-corrected)", 0.0, kp_ - perm_base, 2e-4,
    f"raw plug-in {kp_:.2e}, permutation baseline {perm_base:.2e}")

print("=== 16. Descent lemma ===")
Aq = rng.normal(size=(5, 5)); Qm = Aq.T@Aq + 0.1*np.eye(5); beta = np.linalg.eigvalsh(Qm).max()
Lf = lambda x: 0.5*x@Qm@x
okdec = True; x0 = rng.normal(size=5)
for eta in np.linspace(0.05, 1.95, 20)/beta:
    x = x0.copy()
    for _ in range(50):
        xn = x - eta*(Qm@x)
        okdec &= Lf(xn) <= Lf(x) - eta*(1 - beta*eta/2)*np.sum((Qm@x)**2) + 1e-10
        x = xn
rec_bool("descent bound holds for 0 < eta < 2/beta", okdec, "quadratic loss, 20 step sizes x 50 steps")

nf = sum(not r_["ok"] for r_ in RES)
print(f"\nTOTAL checks: {len(RES)}, failures: {nf}")
json.dump(RES, open("results.json", "w"), indent=1)
sys.exit(1 if nf else 0)
