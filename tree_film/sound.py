"""Everything here is synthesized: wind, soil, creaks, growth shimmer, bloom swell, birdsong, wing beats and a small piano/string score."""
import numpy as np, sys
from scipy.signal import butter, sosfilt, fftconvolve
from scipy.io import wavfile
SR = 48000; D = 14.0; N = int(SR*D); t = np.arange(N)/SR; R = np.random.default_rng(5); out = np.zeros((N, 2))
F = lambda f: f/24.
def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, hi], 'band', fs=SR, output='sos'), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, 'low', fs=SR, output='sos'), x)
def ss(a, b, x): u = np.clip((x-a)/(b-a), 0, 1); return u*u*(3-2*u)
def add(x, at, g=1., pan=0.):
    i = int(at*SR); x = x[:max(0, N-i)]; a = (pan+1)*np.pi/4; out[i:i+len(x), 0] += x*g*np.cos(a)*1.41; out[i:i+len(x), 1] += x*g*np.sin(a)*1.41
def env(n, a, r): e = np.ones(n); a, r = int(a*SR), int(r*SR); e[:a] = np.linspace(0, 1, a); e[-r:] *= np.linspace(1, 0, r)**2; return e
# wind: dry and hollow at first, soft leaf rustle later
for ch in (0, 1):
    w = R.normal(size=N); g = .6+.4*np.sin(t*.9+ch)*np.sin(t*.37+2*ch); out[:, ch] += (bp(w, 160, 520)*.16*g*(1-.6*ss(4, 8, t))+bp(w, 2500, 8000)*.020*ss(5.5, 9, t)*(.7+.3*np.sin(t*2.2+ch)))
# soil: granular crumbs + soft thumps
def grains(at, dur, rate, g, pan):
    n = int(dur*SR); x = np.zeros(n+4000)
    for k in R.integers(0, n, int(rate*dur)): m = R.integers(150, 1500); x[k:k+m] += R.normal(size=m)*np.exp(-np.arange(m)/m*6)*R.uniform(.1, 1)**2
    x = bp(x, 350, 5200)*np.r_[np.sin(np.linspace(0, np.pi, n))**.6, np.zeros(4000)]; add(x, at, g, pan)
def thump(at, g, f0=85):
    n = int(.35*SR); u = np.arange(n)/SR; add(np.sin(2*np.pi*(f0*u-60*u*u))*np.exp(-u*16)+lp(R.normal(size=n), 420)*np.exp(-u*30)*1.4, at, g)
grains(F(28), .5, 90, .32, 0); thump(F(34), .28); grains(F(51), .65, 420, .50, .25); grains(F(53), .65, 380, .45, -.3)
for f in (76, 88): thump(F(f), .55, 95); grains(F(f)-.05, .28, 260, .36, .15)
for f, g in ((2, .10), (41, .14), (68, .10), (98, .15)):            # cloth
    n = int(.4*SR); add(bp(R.normal(size=n), 700, 3500)*env(n, .15, .22), F(f), g, R.uniform(-.4, .4))
# growth: stretching wood creaks + rising leaf flutter
for k in range(26):
    at = 4.6+4.6*(k/26)**.9+R.uniform(0, .1); n = int(R.uniform(.05, .22)*SR); u = np.arange(n)/SR; f = R.uniform(150, 420); ph = np.cumsum(f*(1+.5*u/u[-1])/SR); x = (np.mod(ph*R.uniform(.3, .5), 1)-.5)*np.sin(2*np.pi*ph*3); add(bp(x*env(n, .01, .03), 220, 2600), at, .13, R.uniform(-.6, .6))
x = np.zeros(N)
for k in range(1500):
    at = 4.8+R.beta(2.2, 1.8)*6; i = int(at*SR); m = 900; x[i:i+m] += R.normal(size=m)*np.exp(-np.arange(m)/160)*R.uniform(.2, 1)
add(bp(x, 1800, 7500), 0, .11)
# the green wave: airy whoosh passing outwards + deep bloom
c = np.exp(-((t-9.0)/1.15)**2); sw = R.normal(size=N); out[:, 0] += bp(sw, 250, 1400)*c*.30; out[:, 1] += bp(np.roll(sw, 900), 250, 1400)*c*.30
u = np.maximum(t-7.9, 0); out += (np.sin(2*np.pi*(46*u+4*np.sin(u)))*np.exp(-u*.75)*(1-np.exp(-u*7))*.17)[:, None]
# score (D major): sparse piano -> strings
def piano(f, at, g, pan=0, dur=4.):
    n = int(dur*SR); u = np.arange(n)/SR; x = 0
    for h in range(1, 9): x = x+np.sin(2*np.pi*f*h*np.sqrt(1+.0004*h*h)*u+h)*np.exp(-u*(.9+.55*h)*(f/300)**.4)/h**1.45
    x += .12*lp(R.normal(size=n), 1800)*np.exp(-u*90); add(x*np.minimum(1, u*400), at, g, pan)
m = lambda k: 440*2**((k-69)/12)
for at, k, g in ((.45, 74, .13), (1.35, 69, .11), (2.3, 78, .13), (3.45, 76, .12), (4.5, 74, .14), (5., 78, .13), (5.5, 81, .14), (6., 76, .13), (6.5, 78, .14), (7., 83, .15), (7.35, 81, .14), (7.7, 85, .15), (8.05, 86, .22), (8.05, 62, .2), (8.7, 81, .14), (9.2, 90, .16), (9.8, 88, .15), (10.4, 85, .14), (11., 86, .16), (11.75, 81, .15), (11.75, 57, .13), (12.35, 86, .17), (12.35, 50, .2), (12.6, 90, .13)): piano(m(k), at, g, (k-76)/40)
def pad(ks, a, b, g):
    n = int((b-a)*SR); u = np.arange(n)/SR; at = min(1.3, (b-a)*.45)
    for k in ks:
        for dt in (-.09, .0, .08):
            f = m(k+dt); ph = 2*np.pi*(f*u+.0035*f*np.sin(2*np.pi*5.1*u+k)/5.1)+R.uniform(0, 6); x = sum(np.sin(h*ph)/h**1.7 for h in range(1, 9)); add(x*env(n, at, 1.2), a, g/len(ks), dt*8)
pad([50, 57], .3, 5., .07); pad([50, 57, 62, 66], 4., 7., .15); pad([43, 55, 59, 62, 66], 6., 8.6, .23); pad([38, 50, 57, 62, 66, 69, 74], 7.7, 10.6, .42); pad([43, 55, 62, 67, 71, 74], 9.8, 12.3, .36); pad([38, 50, 57, 62, 66, 69, 78], 11.5, 14., .40)
# birdsong after life returns
def chirp(at, f, pan, g):
    for j in range(R.integers(2, 6)):
        n = int(R.uniform(.05, .13)*SR); u = np.linspace(0, 1, n); fr = f*(1+R.choice([-1, 1])*.22*u+.05*np.sin(u*40)); add(np.sin(2*np.pi*np.cumsum(fr)/SR)*np.sin(np.pi*u)**1.5, at, g, pan); at += R.uniform(.09, .17)
for k in range(17): chirp(8.6+5.0*R.uniform()**.8, R.uniform(2600, 5200), R.uniform(-.9, .9), R.uniform(.03, .085))
for k in range(34):         # wing flutter
    n = int(.09*SR); add(bp(R.normal(size=n), 300, 1500)*np.hanning(n), 10.1+k*.075, .07*np.sin(np.pi*k/34), .8-1.4*k/34)
# room / valley reverb
n = int(2.6*SR); u = np.arange(n)/SR
wet = np.stack([fftconvolve(out[:, c], lp(R.normal(size=n), 5200)*np.exp(-u*2.5)*np.minimum(1, u*80))[:N] for c in (0, 1)], 1); wet *= np.sqrt((out**2).mean()/(wet**2).mean()); y = out+wet*(.22+.28*ss(5, 9, t))[:, None]
y *= (ss(0, .3, t)*(1-ss(13.3, 13.98, t)))[:, None]; y = np.tanh(y/np.abs(y).max()*1.15)/np.tanh(1.15)*.80; wavfile.write(sys.argv[1], SR, (y*32767).astype(np.int16)); print('rms', [round(float(np.sqrt((y[int(i*SR):int((i+1)*SR)]**2).mean())), 3) for i in range(14)])
