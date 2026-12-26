"""python post.py INDIR OUTDIR : bloom, sun shafts, AgX-style tone map, grade, title, fades"""
import os, sys, json, glob; os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
NF = 336
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
A = np.array([[.842479062253094, .0784335999999992, .0792237451477643], [.0423282422610123, .878468636469772, .0791661274605434], [.0423756549057051, .0784336, .879142973793104]]); Ai = np.linalg.inv(A)
def agx(c):
    x = np.maximum(c@A.T.astype(np.float32), 1e-10); x = np.clip((np.log2(x)+12.47393)/(4.026069+12.47393), 0, 1); x2 = x*x; x4 = x2*x2
    x = 15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+.4298*x2+.1191*x-.00232; return x
def look(x, power, sat):
    x = np.maximum(x, 0)**power; l = (x@np.array([.2126, .7152, .0722], np.float32))[..., None]; x = l+sat*(x-l); return np.clip(x@Ai.T.astype(np.float32), 0, 1)
def title(w, h, k):
    S = w/1920; im = Image.new('L', (w, h)); d = ImageDraw.Draw(im); f = ImageFont.truetype('/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf', int(100*S)); s = 'It starts with one.'; sp = 1*S; W = sum(d.textlength(c, f)+sp for c in s)
    x = w*TX; 
    for i, c in enumerate(s):
        a = ss(0, 1, (k-i*.6)/16); d.text((x, h*TY+(1-a)*14*S), c, font=f, fill=int(255*a)); x += d.textlength(c, f)+sp
    return np.asarray(im, np.float32)/255
TX, TY = .06, .065
def process(src, f, jit=True):
    c = cv2.cvtColor(cv2.imread(src, cv2.IMREAD_UNCHANGED).astype(np.float32), cv2.COLOR_BGR2RGB); h, w = c.shape[:2]; c = np.clip(np.nan_to_num(c), 0, 60); J = json.load(open(src[:-4]+'.json')); L = ss(110, 260, f)
    # bloom
    sm = cv2.resize(c, (w//4, h//4), interpolation=cv2.INTER_AREA); lum = sm.max(-1, keepdims=True); hi = sm*np.clip((lum-.9)/(lum+1e-4), 0, 1); hi = np.minimum(hi, 26); b = 0
    for s, a in ((3, .4), (10, .3), (34, .3)): b = b+a*cv2.GaussianBlur(hi, (0, 0), s*w/1920)
    # sun shafts: radial blur of bright sky toward the projected sun
    M = np.array(J['M'])[:3, :3]; d = M.T@np.array(J['sun']); rays = np.zeros_like(sm)
    if d[2] < -.1:
        fx = J['lens']/36*w; sx, sy = w/2+fx*d[0]/-d[2], h/2-fx*d[1]/-d[2]; q = max(abs(sx/w-.5), abs(sy/h-.5)); k = 1-ss(.75, 1.4, q)
        if k > 0:
            r = np.minimum(np.maximum(sm-.75, 0), 2.5); cx, cy = sx/4, sy/4
            for i in range(6):          # log-steps radial smear
                z = 1-.06*2**i*.5 if i < 5 else .25; z = max(z, .3); A2 = np.float32([[z, 0, cx*(1-z)], [0, z, cy*(1-z)]]); r = .5*r+.5*cv2.warpAffine(r, A2, (w//4, h//4), flags=cv2.INTER_LINEAR)
            rays = cv2.GaussianBlur(r, (0, 0), 2)*k*.45
    up = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC); c = c+.32*np.maximum(up(b), 0)+np.maximum(up(rays), 0)*L*np.array([1, .8, .5], np.float32)
    c = c*(2.05-.03*L); x = look(agx(c.astype(np.float32)), (1.22+.18*L)*(1.08+.15*L), (1.17+.31*L)*1.06)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); v = 1-.22*ss(.45, 1.15, np.hypot((xx/w-.5)*1.25, yy/h-.5)*1.55); x = x*v[..., None]
    if f >= 280: 
        a = title(w, h, f-282); sh = cv2.GaussianBlur(a, (0, 0), 14*w/1920); x = x*(1-.35*sh[..., None]); x = x*(1-a[..., None])+a[..., None]*np.array([1, .985, .95], np.float32)
    x = x*(ss(-2, 12, f)*(1-ss(326, 335, f)))
    g = np.random.default_rng(f).normal(0, .005, (h, w)).astype(np.float32); x = x+(g*(.4+x.mean(-1)*(1-x.mean(-1))*2.4))[..., None]
    return (np.clip(x, 0, 1)*255+.5).astype(np.uint8)
if __name__ == '__main__':
    o = sys.argv[2]; os.makedirs(o, exist_ok=True)
    from multiprocessing import Pool
    def job(p):
        f = int(os.path.basename(p)[:4]); q = f'{o}/{f:04d}.png'
        if not os.path.exists(q) or os.path.getmtime(q) < max(os.path.getmtime(p), os.path.getmtime(__file__)): Image.fromarray(process(p, f)).save(q, compress_level=2)
    cv2.setNumThreads(1)
    with Pool(4) as P: P.map(job, sorted(p for p in glob.glob(sys.argv[1]+'/*.exr') if 'tmp' not in os.path.basename(p)))
