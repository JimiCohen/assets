# It starts with one

A 14 s, 1080p, 24 fps film about planting a tree, generated entirely from code: no video models, no downloaded
assets, no photographs. Geometry, materials, animation, lighting, camera, grading and sound are all in these files.

| file | role |
| --- | --- |
| `nodes.py` | shader-node expression helper, per-frame global shader values, aerial-perspective haze |
| `geo.py` | terrain, cracked mud, growing tree, gloved hands (SDF + skinning), grass, conifers, stones |
| `scene.py` | Blender scene, materials, instancing, animation curves, camera, render settings |
| `render.py` / `render_all.sh` | headless Cycles rendering to EXR, resumable |
| `post.py` | bloom, sun shafts, tone mapping, title, fades |
| `sound.py` | synthesized soundtrack |
| `make.sh` | everything, ending in `../final.mp4` |

    uv venv -p 3.11 venv && uv pip install -p venv/bin/python bpy==4.5.18 numpy scipy scikit-image opencv-python-headless pillow
    PY=$PWD/venv/bin/python ./make.sh /path/to/workdir

Needs `ffmpeg` and the Inter font (title only). Takes about 5 hours on 4 CPU cores.
Set `SAVE=scene.blend` when running `render.py` to also write a .blend file.
