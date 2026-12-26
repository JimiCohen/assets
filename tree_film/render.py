"""python render.py OUTDIR FRAMES(a-b[:step] or a,b,c) [pct] [spp] ; resumable: existing frames are skipped"""
import sys, os, time, json, bpy
from scene import *
out, fr = sys.argv[1:3]; pct = int(sys.argv[3]) if len(sys.argv) > 3 else 100; spp = int(sys.argv[4]) if len(sys.argv) > 4 else 32
if '-' in fr: a, b = fr.split('-'); b, _, st = b.partition(':'); frames = range(int(a), int(b)+1, int(st or 1))
else: frames = [int(x) for x in fr.split(',')]
os.makedirs(out, exist_ok=True); t = time.time(); F = Film().build(); settings(pct, spp); print('build', time.time()-t, flush=True)
if os.environ.get('SAVE'): F.apply(0); bpy.ops.wm.save_as_mainfile(filepath=os.environ['SAVE'], compress=True)
for f in frames:
    p = os.path.abspath(f'{out}/{f:04d}.exr')
    if os.path.exists(p): continue
    t = time.time(); F.apply(f); t1 = time.time(); C.scene.render.filepath = p+'.tmp.exr'; bpy.ops.render.render(write_still=True)
    json.dump(dict(sun=[float(x) for x in F.sund], pos=list(F.cam.location), M=[list(r) for r in F.cam.matrix_world], lens=F.cam.data.lens), open(p[:-4]+'.json', 'w')); os.rename(p+'.tmp.exr', p); print('frame', f, 'pose %.1f render %.1f' % (t1-t, time.time()-t1), flush=True)
