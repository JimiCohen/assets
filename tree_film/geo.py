"""Numpy geometry: noise, terrain, growing tree, hands, scatter prototypes."""
import numpy as np, math
from scipy.spatial import cKDTree

def _h(ix, iy, s): 
    n = (ix.astype(np.int64)*374761393 + iy.astype(np.int64)*668265263 + s*1274126177) & 0xffffffff
    n = ((n ^ (n >> 13))*1274126177) & 0xffffffff
    return ((n ^ (n >> 16)) & 0xffff)/65535.
def vnoise(x, y, s=0):
    ix, iy = np.floor(x), np.floor(y); fx, fy = x-ix, y-iy
    fx = fx*fx*fx*(fx*(fx*6-15)+10); fy = fy*fy*fy*(fy*(fy*6-15)+10)
    a, b, c, d = _h(ix, iy, s), _h(ix+1, iy, s), _h(ix, iy+1, s), _h(ix+1, iy+1, s)
    return (a+(b-a)*fx)*(1-fy)+(c+(d-c)*fx)*fy
def fbm(x, y, o=5, s=0, r=.5):
    v = 0; a = 1; n = 0
    for i in range(o):
        v = v+a*vnoise(x, y, s+i); n += a; a *= r; x, y = x*1.97+y*.3+11.3, y*1.97-x*.3+5.7
    return v/n*2-1
def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)

# ---------------------------------------------------------------- terrain
WATER = -42.6
def river_x_y(x): return 268+58*np.sin(x/105.+.5)+20*np.sin(x/47.)
def height(x, y):
    r = np.hypot(x, y)
    z = -40*smooth(11, 84, y+.10*np.abs(x)+7*fbm(x/60, y/60, 3, 3))          # knoll drops into the valley
    z = z+smooth(12, 60, r)*1.8*fbm(x/28, y/28, 4, 7)
    z = z-2.5*smooth(20, 90, -y)
    far = smooth(340, 820, y)
    z = z+far*(38+55*fbm(x/230, y/230, 5, 21))+smooth(340, 540, y)*14*fbm(x/90, y/90, 4, 5)
    z = z+smooth(120, 420, np.abs(x))*(26+30*fbm(x/170, y/170, 4, 31))
    m = smooth(900, 2300, r+300*fbm(x/500, y/500, 3, 9))
    z = z+m*(70+330*np.abs(fbm(x/620, y/620, 6, 41, .5))**.9)
    d = np.abs(y-river_x_y(x)); bank = 1-smooth(24, 62, d+4*fbm(x/20, y/20, 3, 2))
    return z*(1-bank)+(WATER-2.5)*bank

def terrain():
    ns, nr = 1000, 1150
    r = np.concatenate([[0], np.geomspace(.015, 4200, nr)])
    a = np.linspace(0, 2*np.pi, ns, endpoint=False)
    R, A = np.meshgrid(r, a, indexing='ij'); x, y = (R*np.cos(A)).ravel(), (R*np.sin(A)).ravel(); R = R.ravel()
    z = height(x, y)
    near = 1-smooth(5, 14, R); loose = 1-smooth(.27, .45, R+.05*fbm(x*9, y*9, 3, 4))
    # cracked mud: F2-F1 of a jittered point set
    rng = np.random.default_rng(4); L = 31; c = .24
    gx, gy = np.meshgrid(np.arange(-L, L, c), np.arange(-L, L, c))
    P = np.c_[gx.ravel(), gy.ravel()]+rng.uniform(-.42, .42, (gx.size, 2))*c
    wx, wy = x+.035*fbm(x*7, y*7, 3, 1), y+.035*fbm(x*7, y*7, 3, 2)
    i = R < 30; d, k = cKDTree(P).query(np.c_[wx[i], wy[i]], k=2)
    crack = np.zeros_like(x); crack[i] = 1-smooth(.0, .034, d[:, 1]-d[:, 0]); lift = np.zeros_like(x); lift[i] = _h(k[:, 0], k[:, 0]*0, 5)
    z = z+near*(1-loose)*(-.028*crack+.012*lift)+near*.03*fbm(x*1.3, y*1.3, 4, 6)*smooth(.1, 1, R)+near*.004*fbm(x*25, y*25, 3, 8)
    lump = .011*fbm(x*22, y*22, 4, 12)+.006*np.abs(fbm(x*60, y*60, 3, 13))
    ring = .040*np.exp(-((R-.25)/.06)**2)*(1+.55*fbm(x*8, y*8, 3, 14))
    zh = z+loose*lump+ring-.17*(1-smooth(.10, .18, R+.02*fbm(x*14, y*14, 2, 15)))
    zf = z+loose*lump*1.1+.042*(1-smooth(.02, .36, R))
    faces = []
    I = np.arange(nr)[:, None]*ns; J = np.arange(ns)[None]
    q = np.stack([I+J, I+ns+J, I+ns+(J+1) % ns, I+(J+1) % ns], -1).reshape(-1, 4)
    crack = crack*(1-smooth(7, 29, R)); return np.c_[x, y, zh], np.c_[x, y, zf], q, crack, np.clip(loose, 0, 1)

# ---------------------------------------------------------------- growing tree
def norm(v): return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
class Tree:
    """Hierarchical branches that each scale out of their attachment point -> constant topology growth."""
    def __init__(s, seed=1, H=13.5, n1=28, n2=9, n3=6, nleaf=88, leaf=.31, R=.62, sides=(16, 9, 6, 4)):
        rng = np.random.default_rng(seed); s.B = []; s.H = H; s.leafsize = leaf
        def poly(d, L, n, up, wob):
            p = [np.zeros(3)]; d = norm(np.array(d, float))
            for i in range(n-1):
                d = norm(d+np.array([0, 0, up/n])+rng.normal(0, wob, 3)); p.append(p[-1]+d*L/(n-1))
            return np.array(p)
        def add(level, parent, node, pts, r0, r1, birth):
            n = len(pts); t = np.linspace(0, 1, n)
            s.B.append(dict(l=level, p=parent, k=node, pts=pts, r=r0+(r1-r0)*t**.8, birth=birth)); return len(s.B)-1
        tr = poly((0, 0, 1), H, 18, .5, .055); trunk = add(0, -1, 0, tr, R, R*.09, 0.)
        s.B[0]['r'] *= 1+.9*np.exp(-np.linspace(0, 1, 18)*17)
        for i in range(n1):
            u = .24+.74*(i+rng.uniform(0, .6))/n1; k = min(17, int(u*17)); az = i*2.39996+rng.normal(0, .25)
            env = math.sin(math.pi*min(1, (u-.10)/1.0))**.5
            L = H*.71*env*rng.uniform(.82, 1.12); el = -.02+1.05*u**1.7
            d = (math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el))
            b1 = .03+.22*u; r1 = min(s.B[0]['r'][k]*.62, .030*L)
            p1 = add(1, trunk, k, poly(d, L, 10, .55, .10), r1, r1*.18, b1)
            for j in range(n2):
                v = .28+.72*(j+rng.uniform(0, .5))/n2; k2 = min(9, int(v*9.99)); dd = norm(s.B[p1]['pts'][k2]-s.B[p1]['pts'][k2-1])
                q = norm(dd+rng.normal(0, .75, 3)+np.array([0, 0, .28])); L2 = L*.44*(1.15-.6*v)*rng.uniform(.8, 1.2); r2 = s.B[p1]['r'][k2]*.55
                p2 = add(2, p1, k2, poly(q, L2, 6, .3, .14), r2, r2*.25, b1+.035+.07*v)
                for m in range(n3):
                    w = .3+.7*(m+rng.uniform(0, .5))/n3; k3 = min(5, int(w*5.99)); q3 = norm(q+rng.normal(0, .85, 3)+np.array([0, 0, .15]))
                    r3 = s.B[p2]['r'][k3]*.5
                    add(3, p2, k3, poly(q3, L2*.55*rng.uniform(.7, 1.2), 4, .1, .15), r3, r3*.3, b1+.065+.08*v+.03*w)
        # flatten
        off = 0; s.start = []
        for b in s.B: s.start.append(off); off += len(b['pts'])
        s.N = off; s.levels = [[i for i, b in enumerate(s.B) if b['l'] == l] for l in range(4)]
        s.node_branch = np.concatenate([[i]*len(b['pts']) for i, b in enumerate(s.B)])
        s.rel = np.concatenate([b['pts'] for b in s.B]); s.rad = np.concatenate([b['r'] for b in s.B])
        s.birth = np.array([b['birth'] for b in s.B]); s.att = np.array([0 if b['p'] < 0 else s.start[b['p']]+b['k'] for b in s.B])
        # tubes
        V = []; F = []; vo = 0; s.ring = []; s.uv = []
        for i, b in enumerate(s.B):
            n = len(b['pts']); m = sides[b['l']]; tan = norm(np.gradient(b['pts'], axis=0))
            ref = np.array([1, 0, 0]) if abs(tan[0][0]) < .8 else np.array([0, 1, 0]); a1 = norm(np.cross(tan, ref)); a2 = np.cross(tan, a1)
            th = np.arange(m)/m*2*np.pi; fl = 1+(.16*np.cos(5*th+1)+.1*np.cos(3*th))[None]*np.exp(-np.linspace(0, 1, n)*14)[:, None]*(b['l'] == 0)
            V.append((a1[:, None]*np.cos(th)[None, :, None]+a2[:, None]*np.sin(th)[None, :, None])*fl[..., None]); s.ring.append(np.repeat(np.arange(n)+s.start[i], m))
            I = (np.arange(n-1)*m)[:, None]; J = np.arange(m)[None]
            F.append(np.stack([I+J, I+(J+1) % m, I+m+(J+1) % m, I+m+J], -1).reshape(-1, 4)+vo); vo += n*m
        s.dir = np.concatenate([v.reshape(-1, 3) for v in V]); s.ring = np.concatenate(s.ring); s.bfaces = np.concatenate(F)
        # leaves on twigs (6 verts folded blade)
        tw = np.array(s.levels[3]); n = len(tw)*nleaf; bi = np.repeat(tw, nleaf); k = rng.integers(0, 4, n)
        s.lnode = np.array(s.start)[bi]+k; s.lbirth = s.birth[bi]+.01+rng.uniform(0, .10, n)
        ctr = np.array([0, 0, H*.62]); out = rng.normal(0, 1, (n, 3)); s.loff = norm(rng.normal(0, 1, (n, 3)))*rng.uniform(.02, .42, (n, 1))*(H/9.2)
        d = norm(out*.8+np.array([0, 0, -.35])); nn = norm(np.cross(d, rng.normal(0, 1, (n, 3)))*1.+np.array([0, 0, .5])); sd = norm(np.cross(d, nn)); nn = np.cross(sd, d)
        sz = leaf*rng.uniform(.65, 1.25, n)[:, None]
        s.lv = np.stack([0*d, sd*.27*sz+d*.42*sz+nn*.07*sz, d*sz*.5, -sd*.27*sz+d*.42*sz+nn*.07*sz, d*sz-nn*.1*sz], 1)
        base = np.arange(n)[:, None]*5
        s.lfaces = np.concatenate([base+np.array([0, 2, 1]), base+np.array([0, 3, 2]), base+np.array([1, 2, 4]), base+np.array([2, 3, 4])])
        s.lcol = np.repeat(rng.uniform(0, 1, n), 5)
        # soft interior darkening / crown normals helper
        # juvenile leaves of the sapling
        s.jt = np.linspace(.36, 1., 15); s.ja = np.arange(15)*2.39996+.7; s.rng = rng
    def f0(s, g): return (.41/s.H)**(1-g)
    def nodes(s, g):
        """g in 0..1 -> node positions, radii"""
        ft = s.f0(np.clip(g*1.12, 0, 1)); e = np.clip((g-s.birth)/.42, 0, 1); e = 1-(1-e)**2.2
        f = ft*e; f[0] = ft
        P = np.zeros((s.N, 3)); nb = s.node_branch; lv = np.array([b['l'] for b in s.B])[nb]
        for l in range(4):
            m = lv == l; P[m] = s.rel[m]*f[nb[m], None]+(P[s.att[nb[m]]] if l else 0)
        r = s.rad*np.where(nb == 0, ft**1.36, np.maximum(ft**.6*f[nb]**.9, 0))
        return P, r, ft
    def bark(s, g):
        P, r, ft = s.nodes(g); return P[s.ring]+s.dir*r[s.ring, None]
    def leaves(s, g, sway=0.):
        P, r, ft = s.nodes(g); a = np.clip((g-s.lbirth)/.16, 0, 1); a = a*a*(3-2*a)
        c = P[s.lnode]+s.loff*ft**.75*a[:, None]
        if sway is not None:
            ph = c[:, 0]*.6+c[:, 2]*.4; c = c+.05*np.stack([np.sin(ph+sway*2.1), np.cos(ph*1.3+sway*1.7), .5*np.sin(ph*1.7+sway*2.9)], 1)*ft
        return (c[:, None]+s.lv*(a*(.45+.55*ft))[:, None, None]).reshape(-1, 3)
    def juvenile(s, g):
        """broad, detailed sapling leaves; they shrink into the crown as the tree matures"""
        P, r, ft = s.nodes(g); tr = P[:18]; k = (1-smooth(.36, .54, g))*(1+2.2*smooth(0, .3, g)); V = []
        u = np.linspace(0, 1, 9); w = np.linspace(-1, 1, 7); U, W = np.meshgrid(u, w, indexing='ij')
        for t, a in zip(s.jt, s.ja):
            x = t*17; i = min(16, int(x)); p = tr[i]+(tr[i+1]-tr[i])*(x-i)
            L = (.105 if t < .9 else .075)*k*(1.05-.35*abs(t-.6)); el = .25+.9*t**3
            d = np.array([math.cos(a)*math.cos(el), math.sin(a)*math.cos(el), math.sin(el)]); sd = norm(np.cross(d, [0, 0, 1.])); up = np.cross(sd, d)
            pet = .22; uu = np.clip((U-pet)/(1-pet), 0, 1); wd = np.where(U < pet, .018, .30*np.sin(np.pi*uu**.78)**.85+.012*(1-uu))
            droop = -.42*U**2.2; h = .16*np.abs(W)*wd/.3*.45+.018*np.sin(U*34)*np.abs(W)*(U > pet)
            V.append(p+L*(d*U[..., None]+sd*(W*wd)[..., None]+up*(droop+h)[..., None]))
        return np.concatenate([v.reshape(-1, 3) for v in V])
    def juv_faces(s):
        I, J = np.meshgrid(np.arange(8), np.arange(6), indexing='ij'); b = (I*7+J).ravel()
        q = np.stack([b, b+7, b+8, b+1], 1); n = len(s.jt); uv = np.stack(np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 7), indexing='ij'), -1).reshape(-1, 2)
        return np.concatenate([q+63*i for i in range(n)]), np.tile(uv, (n, 1))

def conifer(seed, H=11):
    """tiered conifer: drooping needle sprays as thin blades"""
    rng = np.random.default_rng(seed); V = []; F = []; n = 0; C = []
    for i in range(1500):
        u = rng.uniform(.08, 1)**.8; z = H*u; R = H*.23*(1-u)**.8+.12; a = rng.uniform(0, 6.283); tier = (z*1.6) % 1
        q = R*rng.uniform(.25, 1)*(1.1-.35*tier); c = np.array([math.cos(a)*q, math.sin(a)*q, z-q*.42]); d = norm(np.array([math.cos(a), math.sin(a), -.35])+rng.normal(0, .25, 3))
        sd = norm(np.cross(d, [0, 0, 1])+rng.normal(0, .2, 3)); L = rng.uniform(.5, .95)*(.5+.5*(1-u)); w = L*.3
        V += [c-d*L*.4, c+sd*w, c+d*L*.7, c-sd*w]; F.append((n, n+1, n+2, n+3)); n += 4; C += [rng.uniform()]*4
    return np.array(V), np.array(F), np.array(C)

def grass_clump(seed, n=26, h=.34, spread=.16):
    rng = np.random.default_rng(seed); V = []; F = []; o = 0; C = []
    for i in range(n):
        a = rng.uniform(0, 6.283); r = spread*rng.uniform()**.6; b = np.array([math.cos(a)*r, math.sin(a)*r, -.02]); H = h*rng.uniform(.5, 1.15); l = rng.normal(0, .45, 2)*H; w = rng.uniform(.0035, .0065)*h/.34
        t = rng.uniform(0, 6.283); s = np.array([math.cos(t), math.sin(t), 0])*w; c = rng.uniform()
        for k, u in enumerate((0, .4, .75, 1)):
            p = b+np.array([l[0]*u*u, l[1]*u*u, H*u*(1-.15*u)]); V += [p-s*(1-u*.95), p+s*(1-u*.95)]; C += [c, c]
            if k: F.append((o+2*k-2, o+2*k-1, o+2*k+1, o+2*k))
        o += 8
    return np.array(V), np.array(F), np.array(C)

def flower(seed):
    rng = np.random.default_rng(seed); V = []; F = []; o = 0; C = []
    for i in range(5):
        b = np.array([*rng.normal(0, .09, 2), 0]); H = rng.uniform(.22, .42); top = b+[*rng.normal(0, .04, 2), H]; s = np.array([.003, 0, 0])
        V += [b-s, b+s, top+s, top-s]; F.append((o, o+1, o+2, o+3)); C += [0]*4; o += 4
        for a in np.arange(6)/6*6.283:
            d = np.array([math.cos(a), math.sin(a), .35])*.034; q = np.array([-math.sin(a), math.cos(a), 0])*.014
            V += [top, top+d*.6+q, top+d, top+d*.6-q]; F.append((o, o+1, o+2, o+3)); C += [1]*4; o += 4
    return np.array(V), np.array(F), np.array(C)

def blob(seed, n=2, amp=.35, sub=3):
    """rough stone / soil crumb on an icosphere"""
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1); V = np.array([v.co[:] for v in bm.verts]); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free()
    d = fbm(V[:, 0]*1.6+seed*7.1, V[:, 1]*1.6+V[:, 2]*1.3, 4, seed)+fbm(V[:, 2]*1.6+3, V[:, 1]*1.6-V[:, 0]*1.1, 4, seed+9)
    return V*(1+amp*d)[:, None], F

# ---------------------------------------------------------------- gloved hand (right): fingers +Y, palm -Z, thumb -X
FING = [((-.033, .092, .002), (.046, .028, .024), .0118, .10), ((-.011, .099, .004), (.050, .032, .025), .0122, .02),
        ((.012, .095, .003), (.046, .030, .025), .0118, -.05), ((.032, .084, 0), (.036, .023, .021), .0106, -.15)]
def rot(ax, a):
    ax = norm(np.array(ax, float)); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
def hand_bones(curl, thumb, spread=1.):
    """list of (start, end, radius, 3x3 rotation); curl=(c1,c2,c3) rad"""
    B = [(np.zeros(3), np.array([0, .09, 0.]), .03, np.eye(3))]
    for i, (b, L, r, yaw) in enumerate(FING):
        p = np.array(b); M = rot((0, 0, 1), yaw*spread)
        for l, c in zip(L, curl):
            M = M@rot((1, 0, 0), -c*(1+.06*i)); e = p+M@np.array([0, l, 0]); B.append((p, e, r, M)); p = e; r = r*.95
    p = np.array([-.030, .022, -.008]); M = rot((0, 0, 1), .80)@rot((0, 1, 0), -.5)@rot((0, 0, 1), -thumb[1])@rot((1, 0, 0), -thumb[0])
    for l, r, c in ((.046, .0165, 0), (.036, .0135, thumb[2]), (.028, .0125, thumb[2])):
        M = M@rot((1, 0, 0), -c); e = p+M@np.array([0, l, 0]); B.append((p, e, r, M)); p = e
    return B
REST = ((.12, .12, .10), (.0, .0, .1)); HOLD = ((.55, .55, .35), (.55, .15, .3)); PAT = ((.16, .20, .14), (.15, .35, .1))
def seg(P, a, b):
    ab = b-a; t = np.clip(((P-a)@ab)/(ab@ab), 0, 1); return np.linalg.norm(P-a-t[..., None]*ab, axis=-1), t
def hand():
    from skimage.measure import marching_cubes
    B = hand_bones(*REST, 1.15); h = .0017; lo = np.array([-.125, -.075, -.05]); hi = np.array([.075, .225, .05]); g = [np.arange(l, u, h) for l, u in zip(lo, hi)]
    G = np.stack(np.meshgrid(*g, indexing='ij'), -1)
    smin = lambda a, b, k: -k*np.logaddexp(-a/k, -b/k)
    q = np.abs(G-np.array([0, .052, 0]))-(np.array([.043, .046, .014])-.012); D = np.linalg.norm(np.maximum(q, 0), axis=-1)+np.minimum(q.max(-1), 0)-.013      # palm
    for a, b, r in (((-.022, .03, -.012), (-.033, .06, -.008), .015), ((.03, .02, -.008), (.032, .06, -.006), .013), ((0, -.02, 0), (0, .02, 0), .027)): D = smin(D, seg(G, np.array(a), np.array(b))[0]-r, .006)
    for c in range(5):
        S = np.full(D.shape, 9.)
        for a, b, r, _ in B[1+3*c:4+3*c]:
            d, t = seg(G, a, b); S = smin(S, d-(r-.0012*np.sin(np.pi*t)), .0016)
        D = np.where(True, smin(D, S, .0045 if c < 4 else .007), 0)
    # wrist + knit cuff
    y = G[..., 1]; rr = np.hypot(G[..., 0]/1.18, G[..., 2]/.86); cuff = np.maximum(rr-(.0305+.0012*np.sin(y*900)+.02*np.maximum(-y-.03, 0)*1.), np.abs(y+.042)-.030); D = smin(D, cuff, .003)
    V, F, N, _ = marching_cubes(D, 0, spacing=(h,)*3); V += lo; V[:, [0, 2]] *= (1-.24*smooth(-.036, -.054, V[:, 1]))[:, None]      # knit cuff tucks into the shirt
    W = np.stack([1/np.maximum(seg(V, a, b)[0]-r*.6, .0012)**3.5 for a, b, r, _ in B], 1); W[V[:, 1] < .06, 1:13] *= .0
    W[:, 0] *= 1.6; W /= W.sum(1, keepdims=True)
    def pose(p, sp):
        Q = hand_bones(*p, sp); out = 0
        for i, ((a, _, _, M), (a2, _, _, M2)) in enumerate(zip(B, Q)): out = out+W[:, i:i+1]*((V-a)@(M2@M.T).T+a2)
        return out
    coat = smooth(.004, -.004, V[:, 2]+.003*np.sin(V[:, 0]*160)-.0*V[:, 1]); tips = 1-np.clip(W[:, [0]].sum(1)*1.5, 0, 1); coat = np.maximum(coat, tips*smooth(.12, .135, V[:, 1]))*smooth(-.006, .002, V[:, 1])
    return pose(REST, 1.), F[:, ::-1], pose(HOLD, .9), pose(PAT, .5), coat
LF, LU = .255, .290          # wrist-elbow, elbow-shoulder (adult proportions; the gloved hand is .19 long)
def sleeve():
    """shirt sleeve along -Y from the wrist (origin): button cuff, forearm muscle, elbow folds, upper arm"""
    n, m = 220, 96; L = LF+LU+.14; d = .046+(L-.046)*np.linspace(0, 1, n); th = np.arange(m)/m*2*np.pi; D, A = np.meshgrid(d, th, indexing='ij')
    r = np.interp(d, [.04, .10, .17, .225, .255, .30, .40, .58], [.0372, .0395, .0465, .0485, .0475, .0500, .0560, .0640]); r = np.convolve(np.pad(r, 8, 'edge'), np.ones(17)/17, 'valid')[:, None]
    c, s_ = np.cos(A), np.sin(A)
    # cloth: long drag folds, tight compression folds inside the elbow, slack bunching above the cuff
    drag = fbm(c*1.5+D*7+9, s_*1.5+D*16, 4, 61); el = np.exp(-((D-LF)/.055)**2); bunch = np.exp(-((D-.095)/.030)**2)
    f1 = np.sin((D-LF)*150+2.2*fbm(c*1.2+4, s_*1.2+D*9, 3, 62)+1.2*s_); f2 = np.sin(D*190+2.6*fbm(c*1.3, s_*1.3+D*6, 3, 63))
    w = .0046*drag+.0016*el*f1*(.6+.4*s_)+.0011*bunch*f2+.0009*fbm(c*4+D*20, s_*4+D*60, 3, 64); cuff = 1-smooth(.080, .090, D); w = w*(1-.85*cuff)+.0022*cuff
    w -= .004*np.exp(-((D-.046)/.0015)**2)          # rolled hem edge
    R_ = r+w; wr = 1-smooth(.05, .17, D); V = np.stack([R_*c*(1+.16*wr), -D, R_*s_*(1-.14*wr)], -1)
    # inner wall so the cuff has an opening instead of a paper edge
    V = np.concatenate([V[:1]*[.86, 1, .86]-[0, .03, 0], V[:1]*[.90, 1, .90], V]); n += 2; D = np.concatenate([D[:1], D[:1], D]); A = np.concatenate([A[:1]]*2+[A])
    I = (np.arange(n-1)*m)[:, None]; J = np.arange(m)[None]
    return V.reshape(-1, 3), np.stack([I+J, I+(J+1) % m, I+m+(J+1) % m, I+m+J], -1).reshape(-1, 4), D.ravel(), np.cos(A).ravel(), np.sin(A).ravel()
def arm_ik(S, W, side):
    """two-bone IK. returns shoulder, elbow; the shoulder is allowed to reach forward a little"""
    d = W-S; L = np.linalg.norm(d); mx = (LF+LU)*.965
    if L > mx: S = W-d/L*mx; d = W-S; L = mx
    L = max(L, .16); u = d/L; a = (LU**2-LF**2+L*L)/(2*L); h = math.sqrt(max(LU**2-a*a, 0)); p = np.array([side*.30, -.62, -.72]); p = norm(p-u*(p@u)); return S, S+u*a+p*h
