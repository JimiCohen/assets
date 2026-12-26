import sys, glob; from PIL import Image
P = sorted(glob.glob(sys.argv[1]+'/*.png')); n = int(sys.argv[3]); ims = [Image.open(p).convert('RGB') for p in P]; w = int(sys.argv[4]) if len(sys.argv) > 4 else 640; h = w*9//16; S = Image.new('RGB', (n*w, -(-len(ims)//n)*h))
for i, m in enumerate(ims): S.paste(m.resize((w, h)), ((i % n)*w, i//n*h))
S.save(sys.argv[2])
