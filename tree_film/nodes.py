"""Tiny expression layer over Blender shader nodes + global (per-frame) shader values."""
import bpy
GLOBALS = dict(wave=0.3, fogdens=0.004, fogr=.6, fogg=.62, fogb=.65, glowr=1., glowg=.6, glowb=.3,
               sx=0., sy=1., sz=.2, zenr=.1, zeng=.2, zenb=.45, time=0., cloud=.5, glow=1.)

def globals_group():
    g = bpy.data.node_groups.get('Globals')
    if g: return g
    g = bpy.data.node_groups.new('Globals', 'ShaderNodeTree')
    o = g.nodes.new('NodeGroupOutput')
    for k, v in GLOBALS.items():
        g.interface.new_socket(k, in_out='OUTPUT', socket_type='NodeSocketFloat')
        n = g.nodes.new('ShaderNodeValue'); n.name = k; n.outputs[0].default_value = v
        g.links.new(n.outputs[0], o.inputs[k])
    return g

def set_globals(**kw):
    g = globals_group()
    for k, v in kw.items(): g.nodes[k].outputs[0].default_value = v

class T:
    """node-tree builder"""
    def __init__(s, tree):
        s.t = tree; tree.nodes.clear()
        s.gn = s.n('ShaderNodeGroup'); s.gn.node_tree = globals_group()
    def n(s, typ, props=None, **inp):
        n = s.t.nodes.new(typ)
        for k, v in (props or {}).items(): setattr(n, k, v)
        for k, v in inp.items(): s.put(n.inputs[k.replace('_', ' ')], v)
        return n
    def put(s, sock, v):
        if isinstance(v, bpy.types.Node): v = v.outputs[0]
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif isinstance(v, (tuple, list)) and sock.type == 'RGBA' and len(v) == 3: sock.default_value = (*v, 1)
        else: sock.default_value = v
    def g(s, k): return s.gn.outputs[k]
    def m(s, op, *a, clamp=False):
        n = s.t.nodes.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate(a): s.put(n.inputs[i], v)
        return n.outputs[0]
    def v(s, op, *a):
        n = s.t.nodes.new('ShaderNodeVectorMath'); n.operation = op
        for i, x in enumerate(a):
            s.put(n.inputs['Scale'] if (op == 'SCALE' and i == 1) else n.inputs[i], x)
        return n.outputs['Value'] if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else n.outputs[0]
    def xyz(s, a, b, c): return s.n('ShaderNodeCombineXYZ', X=a, Y=b, Z=c).outputs[0]
    def sep(s, v): return s.n('ShaderNodeSeparateXYZ', Vector=v).outputs
    def mix(s, f, a, b, mode='MIX'):
        n = s.t.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
        s.put(n.inputs[0], f); s.put(n.inputs[6], a); s.put(n.inputs[7], b)
        return n.outputs[2]
    def ss(s, x, a, b, lo=0., hi=1.):
        n = s.n('ShaderNodeMapRange', {'interpolation_type': 'SMOOTHSTEP'})
        for i, q in enumerate((x, a, b, lo, hi)): s.put(n.inputs[i], q)
        return n.outputs[0]
    def noise(s, vec, scale, detail=4., rough=.55, dist=0.):
        return s.n('ShaderNodeTexNoise', Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist).outputs[0]
    def attr(s, name): return s.n('ShaderNodeAttribute', {'attribute_name': name})
    def bump(s, h, strength, dist):
        return s.n('ShaderNodeBump', Height=h, Strength=strength, Distance=dist).outputs[0]
    def fogcol(s, d):
        """horizon haze colour in view direction d, brighter near the sun"""
        c = s.m('MAXIMUM', s.v('DOT_PRODUCT', d, s.xyz(s.g('sx'), s.g('sy'), s.g('sz'))), 0.)
        g = s.m('ADD', s.m('MULTIPLY', s.m('POWER', c, 5.), .35), s.m('MULTIPLY', s.m('POWER', c, 40.), .6))
        g = s.m('MULTIPLY', g, s.g('glow'))
        glow = s.v('SCALE', s.xyz(s.g('glowr'), s.g('glowg'), s.g('glowb')), g)
        return s.v('ADD', s.xyz(s.g('fogr'), s.g('fogg'), s.g('fogb')), glow), c

def material(name, build):
    """build(t) -> surface shader socket; analytic aerial-perspective fog is appended to every material"""
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = T(m.node_tree); surf = build(t)
    if isinstance(surf, bpy.types.Node): surf = surf.outputs[0]
    lp = t.n('ShaderNodeLightPath'); geo = t.n('ShaderNodeNewGeometry')
    col, _ = t.fogcol(t.v('SCALE', geo.outputs['Incoming'], -1.))
    z = t.sep(geo.outputs['Position'])[2]
    hf = t.m('EXPONENT', t.m('MULTIPLY', t.m('MAXIMUM', t.m('ADD', z, 30.), 0.), -.009))
    od = t.m('MULTIPLY', t.m('MULTIPLY', t.m('MAXIMUM', t.m('SUBTRACT', lp.outputs['Ray Length'], 3.), 0.), t.g('fogdens')), hf)
    f = t.m('MULTIPLY', t.m('SUBTRACT', 1., t.m('EXPONENT', t.m('MULTIPLY', od, -1.))), lp.outputs['Is Camera Ray'])
    e = t.n('ShaderNodeEmission', Color=col, Strength=1.)
    mx = t.t.nodes.new('ShaderNodeMixShader')
    t.put(mx.inputs[0], f); t.put(mx.inputs[1], surf); t.put(mx.inputs[2], e)
    out = t.n('ShaderNodeOutputMaterial'); t.put(out.inputs[0], mx)
    m.cycles.emission_sampling = 'NONE'
    return m
