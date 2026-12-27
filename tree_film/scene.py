"""Builds the whole film scene and poses it for any frame.  apply(f) is a pure function of the frame number."""
import bpy, numpy as np, math
from mathutils import Matrix, Euler, Vector
from scipy.interpolate import PchipInterpolator, CubicSpline
import geo as G
from geo import smooth
from nodes import *
FPS, NF = 24, 336
C = bpy.context

def mesh(name, V, F, mats=(), smooth_=True, attrs=None, fmat=None, coll=None):
    me = bpy.data.meshes.new(name); V = np.asarray(V, np.float32); F = np.asarray(F); k = F.shape[1]
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel().astype(np.int32))
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    for m in mats: me.materials.append(m)
    if fmat is not None: me.polygons.foreach_set('material_index', np.asarray(fmat, np.int32))
    me.polygons.foreach_set('use_smooth', np.full(len(F), smooth_))
    for n, a in (attrs or {}).items():
        at = me.attributes.new(n, 'FLOAT', 'POINT'); at.data.foreach_set('value', np.asarray(a, np.float32))
    me.update(calc_edges=True); o = bpy.data.objects.new(name, me); (coll or C.scene.collection).objects.link(o); return o
def setv(o, V): o.data.vertices.foreach_set('co', np.asarray(V, np.float32).ravel()); o.data.update()

# ------------------------------------------------------------------ materials
def principled(t, col, rough=.8, normal=None, spec=.3, **kw):
    n = t.n('ShaderNodeBsdfPrincipled', Roughness=rough, **kw); t.put(n.inputs['Base Color'], col); n.inputs['Specular IOR Level'].default_value = spec
    if normal is not None: t.put(n.inputs['Normal'], normal)
    return n.outputs[0]
def leafshader(t, col, tcol, trans=.45, gloss=.06, rough=.4, normal=None):
    a = t.n('ShaderNodeBsdfDiffuse', Color=col); b = t.n('ShaderNodeBsdfTranslucent', Color=tcol); c = t.n('ShaderNodeBsdfAnisotropic', Color=(1, 1, 1), Roughness=rough)
    if normal is not None:
        for q in (a, b, c): t.put(q.inputs['Normal'], normal)
    m = t.t.nodes.new('ShaderNodeMixShader'); t.put(m.inputs[0], trans); t.put(m.inputs[1], a); t.put(m.inputs[2], b)
    m2 = t.t.nodes.new('ShaderNodeMixShader'); t.put(m2.inputs[0], gloss); t.put(m2.inputs[1], m); t.put(m2.inputs[2], c); return m2.outputs[0]
def m_ground(t):
    p = t.n('ShaderNodeNewGeometry').outputs['Position']; x, y, z = t.sep(p)[0:3]
    flat = t.xyz(x, y, 0.); d = t.v('LENGTH', flat); crack = t.attr('crack').outputs['Fac']; loose = t.attr('loose').outputs['Fac']
    n1 = t.noise(p, .35, 5.); n2 = t.m('ADD', .5, t.m('MULTIPLY', t.m('SUBTRACT', t.noise(p, 9., 6., .65), .5), t.ss(d, 260., 50.))); n3 = t.noise(p, 70., 4., .65); n4 = t.noise(p, .02, 5.)
    ld = t.m('ADD', t.m('LOGARITHM', t.m('ADD', d, .03), math.e), t.m('MULTIPLY', t.m('SUBTRACT', n1, .5), .9))
    grown = t.ss(t.m('SUBTRACT', t.g('wave'), ld), 0., .45)
    dry = t.mix(t.ss(n2, .3, .7), (.26, .165, .095), (.40, .275, .175)); dry = t.mix(t.ss(n4, .4, .62), dry, (.33, .19, .105))
    dry = t.mix(t.m('MULTIPLY', crack, .85), dry, (.05, .03, .018))
    soil = t.mix(t.ss(t.m('ADD', t.m('MULTIPLY', n2, .5), t.m('MULTIPLY', n3, .5)), .35, .65), (.022, .012, .007), (.085, .048, .027)); dry = t.mix(loose, dry, soil)
    # greened land: meadow near, woodland tint far, rock on the mountains
    gr = t.mix(t.ss(n2, .3, .7), (.045, .085, .014), (.10, .155, .028)); gr = t.mix(t.ss(n1, .35, .7), gr, (.13, .16, .035))
    gr = t.mix(t.ss(d, 180., 500.), gr, t.mix(t.ss(t.noise(p, .06, 6., .7), .35, .65), (.018, .045, .012), (.06, .105, .025)))
    col = t.mix(grown, dry, gr); rock = t.ss(t.m('ADD', z, t.m('MULTIPLY', n4, 160.)), 230., 330.); col = t.mix(rock, col, (.20, .19, .19))
    h = t.m('ADD', t.m('MULTIPLY', n2, 1.), t.m('MULTIPLY', n3, .35)); s = principled(t, col, .92, t.bump(h, .55, .02), .15)
    band = t.m('MULTIPLY', t.m('MULTIPLY', grown, t.m('SUBTRACT', 1., grown)), t.m('MULTIPLY', t.g('glow'), .9))
    e = t.n('ShaderNodeEmission', Color=(1., .72, .18), Strength=band); a = t.t.nodes.new('ShaderNodeAddShader'); t.put(a.inputs[0], s); t.put(a.inputs[1], e); return a.outputs[0]
def m_soil(t):
    p = t.n('ShaderNodeTexCoord').outputs['Object']; n = t.noise(p, 60., 6., .7); r = t.n('ShaderNodeObjectInfo').outputs['Random']
    c = t.mix(t.ss(n, .3, .7), (.02, .011, .006), (.085, .048, .027)); return principled(t, t.mix(t.m('MULTIPLY', r, .4), c, (.13, .078, .045)), .95, t.bump(n, .8, .006), .1)
def m_stone(t):
    p = t.n('ShaderNodeTexCoord').outputs['Object']; n = t.noise(p, 3., 6., .7); r = t.n('ShaderNodeObjectInfo').outputs['Random']
    return principled(t, t.mix(r, t.mix(n, (.18, .115, .07), (.42, .30, .20)), (.30, .24, .19)), .9, t.bump(n, .6, .1), .2)
def m_bark(t):
    p = t.n('ShaderNodeTexCoord').outputs['Object']; q = t.v('MULTIPLY', p, (1., 1., .16)); n = t.noise(q, 9., 7., .68, .6); f = t.noise(p, 70., 4.)
    return principled(t, t.mix(t.ss(n, .33, .66), (.045, .028, .017), (.21, .145, .092)), .9, t.bump(t.m('ADD', n, t.m('MULTIPLY', f, .12)), .9, .06), .15)
def m_stem(t):
    return principled(t, (.16, .13, .045), .7)
def m_leaf(t):
    c = t.attr('rnd').outputs['Fac']; r = t.n('ShaderNodeObjectInfo').outputs['Random']
    col = t.mix(c, (.028, .075, .012), (.085, .165, .022)); col = t.mix(t.m('MULTIPLY', t.ss(r, .3, 1.), .55), col, (.10, .125, .02)); return leafshader(t, col, t.mix(c, (.16, .30, .025), (.38, .46, .045)), .5, .07)
def m_juv(t):
    u = t.attr('u').outputs['Fac']; w = t.m('ABSOLUTE', t.attr('w').outputs['Fac']); vein = t.m('ABSOLUTE', t.m('SINE', t.m('SUBTRACT', t.m('MULTIPLY', u, 26.), t.m('MULTIPLY', w, 5.))))
    v = t.m('MAXIMUM', t.ss(vein, .22, .0), t.ss(w, .06, .0)); p = t.n('ShaderNodeTexCoord').outputs['Object']; n = t.noise(p, 60., 3.)
    col = t.mix(n, (.05, .15, .018), (.10, .24, .03)); return leafshader(t, t.mix(t.m('MULTIPLY', v, .6), col, (.22, .36, .09)), t.mix(v, (.26, .50, .035), (.16, .30, .03)), .45, .08, .35, t.bump(t.m('SUBTRACT', 1., v), .4, .001))
def m_needle(t):
    c = t.attr('rnd').outputs['Fac']; r = t.n('ShaderNodeObjectInfo').outputs['Random']; return leafshader(t, t.mix(r, t.mix(c, (.014, .045, .014), (.04, .085, .022)), (.05, .09, .02)), (.09, .15, .03), .3, .05)
def m_grass(t):
    c = t.attr('rnd').outputs['Fac']; r = t.n('ShaderNodeObjectInfo').outputs['Random']; col = t.mix(c, (.05, .115, .015), (.14, .21, .03)); col = t.mix(t.m('MULTIPLY', r, .5), col, (.21, .21, .05)); return leafshader(t, col, t.mix(r, (.26, .40, .05), (.48, .46, .09)), .5, .05)
def m_flower(t):
    c = t.attr('rnd').outputs['Fac']; r = t.n('ShaderNodeObjectInfo').outputs['Random']; pet = t.mix(t.ss(r, .45, .55), (.85, .82, .75), (.90, .52, .06)); return leafshader(t, t.mix(c, (.08, .15, .02), pet), t.mix(c, (.2, .35, .05), pet), .45, .02)
def m_glove(t):
    p = t.xyz(*[t.attr(k).outputs['Fac'] for k in ('rx', 'ry', 'rz')]); k = t.attr('coat').outputs['Fac']; x, y, z = t.sep(p)[0:3]; big = t.noise(p, 45., 4., .6, 1.2); fine = t.noise(p, 500., 3., .7)
    knit = t.m('MULTIPLY', t.m('SINE', t.m('MULTIPLY', x, 2600.)), t.m('SINE', t.m('MULTIPLY', y, 2600.))); dirt = t.ss(t.noise(p, 32., 5., .7), .46, .68)
    fab = t.mix(t.m('MULTIPLY', dirt, .55), (.62, .52, .36), (.17, .10, .055)); rub = t.mix(t.m('MULTIPLY', dirt, .75), (.035, .17, .10), (.11, .066, .037)); edge = t.ss(k, .42, .58)
    h = t.mix(edge, t.m('ADD', t.m('MULTIPLY', knit, .10), big), t.m('ADD', t.m('MULTIPLY', fine, .35), big)); return principled(t, t.mix(edge, fab, rub), t.m('SUBTRACT', .92, t.m('MULTIPLY', edge, .35)), t.bump(h, .6, .004), .35)
def m_sleeve(t):
    """worn red check flannel; pattern lives in cloth coordinates"""
    y = t.attr('len').outputs['Fac']; ca = t.attr('ca').outputs['Fac']; sa = t.attr('sa').outputs['Fac']; ang = t.m('ARCTAN2', sa, ca); q = t.xyz(t.m('MULTIPLY', ca, .05), y, t.m('MULTIPLY', sa, .05))
    warp = t.m('MULTIPLY', t.m('SUBTRACT', t.noise(q, 14., 3.), .5), .012); y2 = t.m('ADD', y, warp); n = t.noise(q, 26., 5., .65); f = t.noise(q, 700., 3., .75); fz = t.noise(q, 240., 3., .7)
    ck = lambda v: t.ss(t.m('ADD', t.m('SINE', v), t.m('MULTIPLY', t.m('SUBTRACT', fz, .5), .35)), -.16, .16); A = ck(t.m('MULTIPLY', y2, 190.)); B = ck(t.m('ADD', t.m('MULTIPLY', ang, 8.), t.m('MULTIPLY', warp, 60.))); k = t.m('MULTIPLY', t.m('ADD', A, B), .5)
    c = t.mix(k, (.235, .024, .018), (.022, .013, .014)); c = t.mix(t.m('MULTIPLY', f, .30), c, (.20, .13, .11)); c = t.mix(t.m('MULTIPLY', t.ss(n, .5, .75), .28), c, (.17, .105, .06))
    dust = t.m('MULTIPLY', t.ss(y, .17, .05), t.ss(n, .38, .62)); c = t.mix(t.m('MULTIPLY', dust, .45), c, (.15, .09, .05))
    st = t.ss(t.m('ABSOLUTE', t.m('SUBTRACT', y, .080)), .0011, .0004); dash = t.ss(t.m('SINE', t.m('MULTIPLY', ang, 75.)), -.2, .2); st = t.m('MULTIPLY', st, dash); c = t.mix(t.m('MULTIPLY', st, .7), c, (.45, .33, .24))
    weave = t.m('ADD', t.m('SINE', t.m('MULTIPLY', t.m('ADD', y, t.m('MULTIPLY', ang, .045)), 4200.)), t.m('MULTIPLY', f, 2.)); h = t.m('ADD', t.m('MULTIPLY', weave, .06), t.m('ADD', n, t.m('MULTIPLY', st, -.3)))
    p = t.n('ShaderNodeBsdfPrincipled', Roughness=.95); t.put(p.inputs['Base Color'], c); p.inputs['Specular IOR Level'].default_value = .08; p.inputs['Sheen Weight'].default_value = .12; p.inputs['Sheen Roughness'].default_value = .45; t.put(p.inputs['Normal'], t.bump(h, .55, .005)); return p.outputs[0]
def m_water(t):
    p = t.n('ShaderNodeNewGeometry').outputs['Position']; n = t.noise(t.v('MULTIPLY', p, (1., 2.2, 1.)), .55, 4., .6); return principled(t, (.012, .055, .06), .06, t.bump(n, .25, .5), .6)
def m_bird(t): return principled(t, (.03, .028, .03), .7)

def world():
    w = bpy.data.worlds.new('W'); C.scene.world = w; w.use_nodes = True; t = T(w.node_tree)
    d = t.n('ShaderNodeTexCoord').outputs['Generated']; x, y, z = t.sep(d)[0:3]; fog, c = t.fogcol(d)
    zen = t.xyz(t.g('zenr'), t.g('zeng'), t.g('zenb')); up = t.m('MAXIMUM', z, 0.); f = t.m('POWER', t.ss(up, -.02, .62), .62); sky = t.mix(f, fog, zen)
    q = t.v('SCALE', t.xyz(x, y, 0.), t.m('DIVIDE', 1., t.m('ADD', up, .13))); q = t.v('ADD', q, t.xyz(t.m('MULTIPLY', t.g('time'), .35), t.m('MULTIPLY', t.g('time'), -.55), t.m('MULTIPLY', t.g('time'), .22)))
    n = t.noise(q, .95, 8., .56, .35); lo = t.m('SUBTRACT', .74, t.m('MULTIPLY', t.g('cloud'), .36)); cl = t.m('MULTIPLY', t.ss(n, lo, t.m('ADD', lo, .24)), t.ss(up, .02, .16)); thick = t.ss(n, t.m('ADD', lo, .08), t.m('ADD', lo, .34))
    glow = t.v('SCALE', t.xyz(t.g('glowr'), t.g('glowg'), t.g('glowb')), t.m('MULTIPLY', t.g('glow'), t.m('ADD', .25, t.m('MULTIPLY', t.m('POWER', c, 4.), 1.1))))
    lit = t.v('ADD', t.v('SCALE', t.xyz(t.g('fogr'), t.g('fogg'), t.g('fogb')), .95), glow); dark = t.v('SCALE', lit, .55); sky = t.mix(cl, sky, t.mix(thick, lit, dark))
    disc = t.m('MULTIPLY', t.ss(c, .99982, .99993), t.m('MULTIPLY', 55., t.g('glow'))); lp = t.n('ShaderNodeLightPath').outputs['Is Camera Ray']
    sky = t.v('ADD', sky, t.v('SCALE', t.xyz(t.g('glowr'), t.g('glowg'), t.g('glowb')), t.m('MULTIPLY', disc, lp)))
    t.put(t.n('ShaderNodeOutputWorld').inputs[0], t.n('ShaderNodeBackground', Color=sky, Strength=1.)); w.cycles.sampling_method = 'MANUAL'; w.cycles.sample_map_resolution = 512

# ------------------------------------------------------------------ instancing
class Scatter:
    def __init__(s, name, protos, P, rot, scl, idx, tilt=None):
        s.base = scl; n = len(P); me = bpy.data.meshes.new(name); me.vertices.add(n); me.vertices.foreach_set('co', P.astype(np.float32).ravel()); s.d = np.hypot(P[:, 0], P[:, 1]); s.me = me
        s.off = .9*G.fbm(P[:, 0]*.35, P[:, 1]*.35, 3, 77)*.5
        R = np.zeros((n, 3), np.float32) if tilt is None else tilt.astype(np.float32); R[:, 2] = rot
        me.attributes.new('scl', 'FLOAT', 'POINT').data.foreach_set('value', scl.astype(np.float32)); me.attributes.new('idx', 'INT', 'POINT').data.foreach_set('value', idx.astype(np.int32)); me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', R.ravel())
        o = bpy.data.objects.new(name, me); C.scene.collection.objects.link(o); col = bpy.data.collections.new(name+'_p')
        for i, p in enumerate(protos):
            p.name = f'{name}_{i:02d}'
            for c in list(p.users_collection): c.objects.unlink(p)
            col.objects.link(p)
        ng = bpy.data.node_groups.new(name, 'GeometryNodeTree'); ng.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); ng.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        N = ng.nodes.new; L = ng.links.new; i, out, iop, ci = N('NodeGroupInput'), N('NodeGroupOutput'), N('GeometryNodeInstanceOnPoints'), N('GeometryNodeCollectionInfo'); ci.inputs[0].default_value = col; ci.inputs['Separate Children'].default_value = True; ci.inputs['Reset Children'].default_value = True
        def at(nm, ty): a = N('GeometryNodeInputNamedAttribute'); a.data_type = ty; a.inputs[0].default_value = nm; return a.outputs[0]
        cmp = N('FunctionNodeCompare'); L(at('scl', 'FLOAT'), cmp.inputs[0]); cmp.inputs[1].default_value = .01
        L(i.outputs[0], iop.inputs['Points']); L(cmp.outputs[0], iop.inputs['Selection']); L(ci.outputs[0], iop.inputs['Instance']); iop.inputs['Pick Instance'].default_value = True
        L(at('idx', 'INT'), iop.inputs['Instance Index']); L(at('rot', 'FLOAT_VECTOR'), iop.inputs['Rotation']); L(at('scl', 'FLOAT'), iop.inputs['Scale']); L(iop.outputs[0], out.inputs[0]); o.modifiers.new('s', 'NODES').node_group = ng; s.last = None
    def grow(s, lnw, width, lag=0.):
        x = np.clip((lnw-lag-np.log(s.d+.03)-s.off)/width, 0, 1); k = 1-(1-x)**3; k = k+.22*np.sin(np.pi*x)*x      # slight overshoot = springy
        s.set(s.base*k)
    def set(s, v):
        if s.last is not None and np.array_equal(s.last, v): return
        s.last = v; s.me.attributes['scl'].data.foreach_set('value', v.astype(np.float32)); s.me.update()

# ------------------------------------------------------------------ animation curves
def curve(keys):
    k = sorted(keys); x = [a[0] for a in k]; y = np.array([np.atleast_1d(a[1]) for a in k], float); p = PchipInterpolator(x, y); lo, hi = x[0], x[-1]
    return lambda f: p(min(max(f, lo), hi))
def scurve(keys):
    x = [a[0] for a in keys]; y = np.array([a[1] for a in keys], float); p = CubicSpline(x, y, bc_type='clamped'); return lambda f: p(min(max(f, x[0]), x[-1]))
ZS = curve([(0, .17), (8, .150), (34, .0), (400, 0)])
FILL = curve([(52, 0), (65, .85), (76, .85), (79, .95), (88, .95), (91, 1)])
GROW = curve([(98, 0), (122, .10), (160, .42), (205, .80), (250, 1.), (400, 1.)])
WAVE = curve([(0, -4.), (138, -4.), (150, -1.6), (200, 1.7), (232, 3.7), (262, 5.4), (290, 8.2), (306, 10.), (400, 10)])
CAM = scurve([(0, (0, -.60, .80)), (50, (.01, -.56, .74)), (92, (0, -.62, .80)), (128, (-.12, -1.75, 1.15)), (165, (-1.3, -8.0, 1.9)), (205, (-4.0, -27., 5.)), (250, (-6., -41., 12.)), (336, (-13., -56., 25.))])
TGT = scurve([(0, (0, .03, .20)), (50, (0, .02, .10)), (92, (0, .03, .18)), (128, (0, .0, .62)), (165, (0, 0, 2.6)), (205, (.3, 0, 6.4)), (250, (0., 10, 8.)), (336, (-4., 30, 15.5))])
LENS = curve([(0, 27), (95, 27), (165, 24), (250, 26), (336, 28)])
def rejoin(old, keys, f1=128):
    """new opening keys, matching position and velocity of the original path at f1"""
    x = [k[0] for k in keys]+[f1]; y = np.array([k[1] for k in keys]+[old(f1)], float); sp = CubicSpline(x, y, bc_type=((1, np.zeros(3)), (1, (old(f1+.01)-old(f1-.01))/.02))); return lambda f: old(f) if f >= f1 else sp(max(f, 0))
CAM = rejoin(CAM, [(0, (0, -.41, .62)), (48, (.008, -.385, .565)), (74, (0, -.465, .67)), (92, (0, -.50, .71))]); TGT = rejoin(TGT, [(0, (0, .03, .16)), (48, (0, .02, .105)), (74, (0, .02, .125)), (92, (0, .025, .155))]); LENS_ = LENS; LENS = lambda f: LENS_(f)-4.5*(1-smooth(90, 128, f))
SUNAZ = curve([(0, -62), (95, -56), (205, 8), (260, 17), (336, 19)]); SUNEL = curve([(0, 30), (95, 32), (165, 38), (230, 16), (336, 10.5)])      # az from +Y toward +X
LOOK = curve([(0, 0), (120, 0), (200, .55), (270, 1), (400, 1)])
TIME = curve([(0, 0), (95, .12), (120, .5), (225, 5.6), (260, 6.3), (336, 6.8)])
def hold(z): return (.090, -.064, z-.055+.052), (-26, 64, 25)
RK = [(0, *hold(ZS(0)[0]), 1, 0)]+[(f, *hold(ZS(f)[0]), 1, 0) for f in range(4, 35, 3)]+[(36, *hold(0), 1, 0), (43, (.155, -.068, .037), (-24, 60, 25), .5, 0), (50, (.27, -.10, .10), (-20, 62, 24), .3, .4), (54, (.27, -.09, .075), (-14, 60, 34), .4, .4),
     (64, (.135, -.115, .085), (-12, 34, 32), .3, .6), (70, (.125, -.150, .150), (-10, 8, 30), 0, 1), (76, (.118, -.140, .083), (-9, 5, 30), 0, 1), (82, (.115, -.155, .135), (-7, 8, 30), 0, 1), (88, (.112, -.140, .079), (-9, 4, 30), 0, 1), (92, (.116, -.15, .085), (-8, 5, 30), 0, 1),
     (99, (.17, -.24, .17), (-12, 18, 20), .2, .6), (112, (.36, -.80, .20), (-30, 30, 5), .3, 0), (118, (.4, -1.6, -.4), (-30, 30, 5), .3, 0)]
RH = curve([(k[0], (*k[1], *k[2], k[3], k[4])) for k in RK])

class Film:
    def build(s):
        bpy.ops.wm.read_factory_settings(use_empty=True); world(); sc = C.scene; M = {k[2:]: material(k[2:], v) for k, v in globals().items() if k.startswith('m_')}; rng = np.random.default_rng(11)
        s.Vh, s.Vf, F, cr, lo = G.terrain(); s.ground = mesh('ground', s.Vh, F, [M['ground']], attrs=dict(crack=cr, loose=lo)); s.near = np.hypot(s.Vh[:, 0], s.Vh[:, 1]) < 1
        W = np.array([[-1500, -200, 0], [1500, -200, 0], [1500, 900, 0], [-1500, 900, 0]]); s.water = mesh('water', W, [(0, 1, 2, 3)], [M['water']])
        # hero tree
        t = s.tree = G.Tree(); s.bark = mesh('bark', t.bark(0), t.bfaces, [M['bark']]); s.leaf = mesh('leaves', t.leaves(0), t.lfaces, [M['leaf']], False, dict(rnd=t.lcol)); jf, uv = t.juv_faces(); s.juv = mesh('juv', t.juvenile(0), jf, [M['juv']], attrs=dict(u=uv[:, 0], w=uv[:, 1]))
        V, F = G.blob(3, amp=.22, sub=5); V = V*(1+.10*G.fbm(V[:, 0]*7, V[:, 1]*7+V[:, 2]*5, 4, 2))[:, None]; s.ball = mesh('ball', V*[.052, .052, .062]+[0, 0, -.056], F, [M['soil']])
        roots = []; rf = []; o = 0
        for i in range(34):
            p = G.norm(rng.normal(0, 1, 3)*[1, 1, .8]+[0, 0, -.6])*.05+[0, 0, -.058]; d = G.norm(p-[0, 0, -.05]); pts = [p]
            for k in range(7): d = G.norm(d+rng.normal(0, .35, 3)+[0, 0, -.25]); pts.append(pts[-1]+d*.0075)
            for k, q in enumerate(pts):
                r = .0011*(1-k/8); roots += [q+[r, 0, 0], q+[-r/2, r, 0], q+[-r/2, -r, 0]]
                if k: rf += [(o+3*k-3+a, o+3*k-3+(a+1) % 3, o+3*k+(a+1) % 3, o+3*k+a) for a in range(3)]
            o += 24
        s.roots = mesh('roots', roots, rf, [M['stem']])
        # hands
        r, F, H, Pp, coat = G.hand(); sv, sf, sl_, sca, ssa = G.sleeve(); s.hands = []
        for sg in (1, -1):
            mir = np.array([sg, 1, 1]); fl = lambda q: q if sg > 0 else q[:, ::-1]
            arm = bpy.data.objects.new('rig', bpy.data.armatures.new('rig')); sc.collection.objects.link(arm); C.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')
            for nm, h0, h1 in (('hand', 0, .1), ('fore', -G.LF, 0), ('upper', -G.LF-G.LU, -G.LF)): b_ = arm.data.edit_bones.new(nm); b_.head = (0, h0, 0); b_.tail = (0, h1, 0); b_.roll = 0
            bpy.ops.object.mode_set(mode='OBJECT')
            for pb in arm.pose.bones: pb.rotation_mode = 'QUATERNION'
            h = mesh('hand', r*mir, fl(F), [M['glove']], attrs=dict(coat=coat, rx=r[:, 0], ry=r[:, 1], rz=r[:, 2])); h.shape_key_add(name='b')
            for nm, K in (('hold', H), ('pat', Pp)): k = h.shape_key_add(name=nm); k.data.foreach_set('co', (K*mir).astype(np.float32).ravel())
            sl = mesh('sleeve', sv*mir, fl(sf), [M['sleeve']], attrs=dict(len=sl_, ca=sca, sa=ssa)); hw = smooth(-.050, .006, r[:, 1]); fw = smooth(-G.LF-.050, -G.LF+.050, sv[:, 1])
            for o, wts in ((h, dict(hand=hw, fore=1-hw)), (sl, dict(fore=fw, upper=1-fw))):
                for nm, w in wts.items():
                    vg = o.vertex_groups.new(name=nm); qn = np.round(w*50).astype(int)
                    for lv in np.unique(qn):
                        if lv: vg.add(np.nonzero(qn == lv)[0].tolist(), lv/50, 'REPLACE')
                md = o.modifiers.new('a', 'ARMATURE'); md.object = arm
            s.hands.append((h, sl, sg, arm))
        # crumbs & stones
        soil = [mesh('c', *G.blob(i, amp=.5, sub=2), [M['soil']]) for i in range(5)]; n = 2600; a = rng.uniform(0, 6.283, n); rr = np.abs(rng.normal(.265, .075, n)); keep = rr > .19; a, rr = a[keep], rr[keep]; n = len(a); x, y = rr*np.cos(a), rr*np.sin(a)
        from scipy.spatial import cKDTree
        s.kd = cKDTree(s.Vh[s.near][:, :2]); _, i = s.kd.query(np.c_[x, y]); sz = .0022+.010*rng.uniform(size=n)**5; s.crP = np.c_[x, y]; s.cri = i
        s.crumbs = Scatter('crumb', soil, np.c_[x, y, s.Vh[s.near][i, 2]+sz*.4], a, sz, rng.integers(0, 5, n), rng.uniform(0, 6, (n, 3)))
        st = [mesh('s', *G.blob(i+20, amp=.45, sub=2), [M['stone']]) for i in range(5)]; n = 5000; a = rng.uniform(0, 6.283, n); rr = np.exp(rng.uniform(np.log(.42), np.log(40), n)); x, y = rr*np.cos(a), rr*np.sin(a); sz = rr**.35*(.004+.035*rng.uniform(size=n)**7); _, i = cKDTree(s.Vh[:, :2]).query(np.c_[x, y]); Scatter('stone', st, np.c_[x, y, s.Vh[i, 2]+sz*.25], a, sz, rng.integers(0, 5, n), rng.uniform(0, 6, (n, 3)))
        # grass / flowers: dense in the camera corridor, thinning outward
        def spread(n, lo, hi, pw=1.): a = rng.uniform(0, 6.283, n); r = lo+(hi-lo)*rng.uniform(size=n)**pw; return r*np.cos(a), r*np.sin(a), a
        gp = [mesh('g', *G.grass_clump(i)[:2], [M['grass']], True, dict(rnd=G.grass_clump(i)[2])) for i in range(5)]
        x, y, a = spread(150000, .10, 75, .72); x2, y2, a2 = spread(9000, .06, 7, .8); x, y, a = np.r_[x, x2], np.r_[y, y2], np.r_[a, a2]; r = np.hypot(x, y); sc_ = (.55+.75*rng.uniform(size=len(x)))*(1+r/60)*(.75+.6*G.fbm(x/3, y/3, 3, 50)); sc_ = np.where(r < 1.0, sc_*.55, sc_)
        s.grass = Scatter('grass', gp, np.c_[x, y, G.height(x, y)], a, np.maximum(sc_, .2), rng.integers(0, 5, len(x)))
        fl = [mesh('f', *G.flower(i)[:2], [M['flower']], False, dict(rnd=G.flower(i)[2])) for i in range(4)]; x, y, a = spread(26000, .7, 70, .72); k = G.fbm(x/6, y/6, 3, 90) > .02; x, y, a = x[k], y[k], a[k]; s.flow = Scatter('flower', fl, np.c_[x, y, G.height(x, y)], a, rng.uniform(.8, 1.7, len(x)), rng.integers(0, 4, len(x)))
        # forest
        pr = []
        for i in range(4):
            q = G.Tree(30+i, H=8+i*.7, n1=13, n2=5, n3=3, nleaf=17, leaf=.62, R=.28, sides=(7, 4, 3, 3)); B, L = q.bark(1), q.leaves(1, None); pr.append((B, q.bfaces, L, q.lfaces, q.lcol))
        protos = []
        for B, bf, L, lf, lc in pr:
            bt = np.concatenate([bf[:, [0, 1, 2]], bf[:, [0, 2, 3]]]); protos.append(mesh('t', np.r_[B, L], np.r_[bt, lf+len(B)], [M['bark'], M['leaf']], False, dict(rnd=np.r_[np.zeros(len(B)), lc]), np.r_[np.zeros(len(bt)), np.ones(len(lf))]))
        for i in range(3): V, F, c = G.conifer(i, 10+2*i); protos.append(mesh('t', V, F, [M['needle']], False, dict(rnd=c)))
        n = 60000; a = rng.uniform(-.95, .95, n); r = np.sqrt(rng.uniform(26**2, 1000**2, n)); r2 = rng.uniform(26, 260, n); r = np.where(rng.uniform(size=n) < .22, r2, r); x, y = r*np.sin(a), r*np.cos(a)
        dens = smooth(-.28, .12, G.fbm(x/70, y/70, 4, 60)+.25*smooth(90, 200, r)-.35*(1-smooth(26, 80, r))); ok = (rng.uniform(size=n) < dens*np.where((y > 40)&(y < 262)&(np.abs(x) < 60+.55*y), .012, .5))&(np.abs(y-G.river_x_y(x)) > 58)&(G.height(x, y) > G.WATER+1)&(G.height(x, y) < 130)&((G.height(x, y) < -34)|(np.abs(x) > 36+.34*y)); x, y, r = x[ok], y[ok], r[ok]
        cn = G.fbm(x/120, y/120, 3, 70)+.0012*r > .22; s.forest = Scatter('tree', protos, np.c_[x, y, G.height(x, y)-.15], rng.uniform(0, 6.283, len(x)), rng.uniform(.65, 1.25, len(x)), np.where(cn, rng.integers(4, 7, len(x)), rng.integers(0, 4, len(x)))); print('trees', len(x), 'grass', len(a2)+150000)
        # birds
        s.nb = 26; s.bp = np.c_[rng.normal(0, 7, s.nb), rng.normal(0, 7, s.nb), rng.normal(0, 2.0, s.nb)]; s.bph = rng.uniform(0, 6.28, s.nb); s.birds = mesh('birds', np.zeros((s.nb*9, 3)), np.concatenate([np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (0, 3, 6), (0, 6, 7), (1, 8, 2), (2, 8, 3)])+9*i for i in range(s.nb)]), [M['bird']], False)
        s.sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(s.sun); s.sun.data.angle = math.radians(1.3)
        s.cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(s.cam); sc.camera = s.cam; s.cam.data.sensor_width = 36; s.cam.data.clip_start = .02; s.cam.data.clip_end = 9000; s.cam.data.dof.use_dof = True
        s.bake(); return s
    def campose(s, f):
        p = CAM(f).copy(); q = TGT(f).copy(); k = 1-smooth(110, 170, f); t = f/24     # breathing / handheld, fading into the glide
        press = sum(math.exp(-((f-c)/2.5)**2) for c in (76, 88)); p += k*np.array([.010*math.sin(t*2.1), .006*math.sin(t*1.7+1), .012*math.sin(t*2.6)-.012*press]); q += k*np.array([.012*math.sin(t*1.9+2), .008*math.sin(t*2.4), 0]); v = Vector(q-p); e = v.to_track_quat('-Z', 'Y').to_euler(); e.rotate_axis('Z', k*.012*math.sin(t*1.5)); return p, e, v.length
    def bake(s):
        """keyframes for everything that should motion-blur"""
        prev = None
        for f in range(-1, NF+3):
            p, e, L = s.campose(f); e = Euler(e, 'XYZ') if prev is None else e.to_quaternion().to_euler('XYZ', prev); prev = e; s.cam.location = p; s.cam.rotation_euler = e; s.cam.data.lens = LENS(f)[0]; s.cam.data.dof.focus_distance = L if f < 170 else max(L, 18); s.cam.data.dof.aperture_fstop = 5.6
            s.cam.keyframe_insert('location', frame=f); s.cam.keyframe_insert('rotation_euler', frame=f); s.cam.data.keyframe_insert('lens', frame=f); s.cam.data.dof.keyframe_insert('focus_distance', frame=f)
            if f < 125:
                for o in (s.bark, s.juv, s.ball, s.roots): o.location.z = ZS(f)[0]; o.keyframe_insert('location', index=2, frame=f)
                for h, sl, sg, arm in s.hands:
                    # left hand trails the right by a frame or two once planting starts, so the pair never looks mirrored
                    k = RH(f if sg > 0 or f < 38 else f-1.5*smooth(38, 46, f)); j = .004*math.sin(f*.21+sg)*smooth(38, 50, f)
                    W = np.array([sg*k[0], k[1]+j-(.018*smooth(66, 72, f) if sg < 0 else 0), k[2]+j*.5+(.012*smooth(66, 72, f) if sg < 0 else 0)]); H_ = Euler([math.radians(a) for a in (k[3], sg*k[4], sg*k[5])], 'YXZ').to_matrix()
                    Sh, El = G.arm_ik(np.array(p)+[sg*.185, -.10, -.165], W, sg); hx = np.array(H_.col[0])
                    def frame(o, y): y = G.norm(y); x = G.norm(hx-y*(hx@y)); z = np.cross(x, y); return Matrix([[x[i], y[i], z[i], o[i]] for i in range(3)]+[[0, 0, 0, 1]])
                    Rf = frame(W, W-El); Ru = frame(El, El-Sh) @ Matrix.Translation((0, G.LF, 0)); Mh = Matrix.Translation(W) @ H_.to_4x4()
                    for nm, X in (('hand', Mh), ('fore', Rf), ('upper', Ru)):
                        pb = arm.pose.bones[nm]; X = arm.data.bones[nm].matrix_local.inverted() @ X @ arm.data.bones[nm].matrix_local; q = X.to_quaternion(); old = pb.get('q')
                        if old is not None and q.dot(Vector(old) if False else type(q)(old)) < 0: q.negate()
                        pb['q'] = list(q); pb.location = X.to_translation(); pb.rotation_quaternion = q; pb.keyframe_insert('location', frame=f); pb.keyframe_insert('rotation_quaternion', frame=f)
                    for nm, v in zip(('hold', 'pat'), k[6:8]): b = h.data.shape_keys.key_blocks[nm]; b.value = float(np.clip(v, 0, 1)); b.keyframe_insert('value', frame=f)
        for h, sl, _, arm in s.hands:
            for o in (h, sl):
                for f, v in ((0, False), (118, True)): o.hide_render = v; o.keyframe_insert('hide_render', frame=f)
    def apply(s, f):
        sc = C.scene; sc.frame_set(f); w = float(WAVE(f)[0]); g = float(GROW(f)[0]); L = float(LOOK(f)[0]); fi = float(FILL(f)[0])
        if fi != getattr(s, '_fi', -1):
            s._fi = fi; V = s.Vh.copy(); V[s.near] = s.Vh[s.near]*(1-fi)+s.Vf[s.near]*fi; setv(s.ground, V); me = s.crumbs.me; z = V[s.near][s.cri, 2]; pull = 1-.38*fi*(np.arange(len(z)) % 3 > 0); xy = s.crP*pull[:, None]; _, i = s.kd.query(xy); P = np.c_[xy, V[s.near][i, 2]+s.crumbs.base*.4]; me.vertices.foreach_set('co', P.astype(np.float32).ravel()); me.update()
        if g != getattr(s, '_g', -1) or g > .4:
            t = s.tree; t_ = f/24
            if g != getattr(s, '_g', -1): setv(s.bark, t.bark(g)); setv(s.juv, t.juvenile(g))
            setv(s.leaf, t.leaves(g, t_)); s._g = g
        s.leaf.hide_render = g < .08; s.juv.hide_render = g > .54; s.ball.hide_render = s.roots.hide_render = f > 72
        s.grass.grow(w, .9, .15); s.flow.grow(w, .9, .55); s.forest.grow(w, 1.0, .1); s.water.location.z = G.WATER-2.6*(1-smooth(4.6, 5.8, w))
        a = math.radians(SUNAZ(f)[0]); e = math.radians(SUNEL(f)[0]); d = np.array([math.sin(a)*math.cos(e), math.cos(a)*math.cos(e), math.sin(e)]); s.sund = d; s.sun.rotation_euler = Vector(d).to_track_quat('Z', 'Y').to_euler(); s.sun.data.energy = 3.0+2.6*L; mixv = lambda p, q: [x+(y-x)*L for x, y in zip(p, q)]; s.sun.data.color = mixv((1, .86, .70), (1, .76, .48))
        fc = mixv((.52, .45, .37), (.44, .55, .64)); z = mixv((.27, .30, .33), (.09, .27, .62)); gl = mixv((.9, .66, .42), (1.75, 1.12, .50))
        set_globals(wave=w, fogdens=.0032-.00235*L, fogr=fc[0], fogg=fc[1], fogb=fc[2], zenr=z[0], zeng=z[1], zenb=z[2], glowr=gl[0], glowg=gl[1], glowb=gl[2], sx=d[0], sy=d[1], sz=d[2], time=float(TIME(f)[0]), cloud=.72-.27*L, glow=.45+.75*L)
        # birds sweep right-to-left behind the crown
        s.birds.hide_render = f < 236
        if f >= 236:
            u = (f-236)/100; c = np.array([58-95*u, 62-10*u, 9+9*u]); V = []; dr = G.norm(np.array([-1, -.12, .11])); sd = np.array([-.12, 1, 0]); up = np.array([.1, 0, 1.])
            for p, ph in zip(s.bp, s.bph):
                q = c+p+np.array([0, 0, .6])*math.sin(f*.05+ph); fl = math.sin(f*.95+ph*3)*.75 if math.sin(f*.06+ph) > -.55 else .22; w1 = sd*.42+up*.42*fl; w2 = sd*.95+up*(.42*fl+.40*fl*.7); w1b = -sd*.42+up*.42*fl; w2b = -sd*.95+up*(.42*fl+.28*fl)
                V += [q+dr*.17+.0*up, q+dr*.10+w1, q-dr*.14+w1*.95, q-dr*.16, q-dr*.05+w2, q-dr*.16+w2*.8, q+dr*.10+w1b, q-dr*.05+w2b, q-dr*.42]
                V[-1] = q-dr*.40
            setv(s.birds, V)
        C.view_layer.update()

def settings(pct=100, spp=32, blur=True):
    sc = C.scene; r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, pct; r.fps = FPS; sc.frame_start, sc.frame_end = 0, NF-1; c = sc.cycles; c.device = 'CPU'; c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .06; c.adaptive_min_samples = 4
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'FAST'; c.denoising_quality = 'BALANCED'; c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 2; c.transmission_bounces = 3; c.transparent_max_bounces = 4; c.caustics_reflective = c.caustics_refractive = False; c.sample_clamp_indirect = 4; c.sample_clamp_direct = 30; c.use_animated_seed = True
    r.use_persistent_data = True; r.use_motion_blur = blur; r.motion_blur_shutter = .5; r.image_settings.file_format = 'OPEN_EXR'; r.image_settings.color_depth = '16'; r.image_settings.exr_codec = 'DWAA'; r.image_settings.color_mode = 'RGB'; sc.view_settings.view_transform = 'Raw'
