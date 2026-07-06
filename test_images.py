import os
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
MODEL_NAME = 'openmmlab/upernet-swin-base'

print(f'Loading model on {device}...')
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = UperNetForSemanticSegmentation.from_pretrained(MODEL_NAME).to(device).eval()
id2label = model.config.id2label
num_classes = len(id2label)
rng = np.random.default_rng(42)
PALETTE = rng.integers(0, 256, size=(num_classes, 3), dtype=np.uint8)

MAX_SIDE = 1024

@torch.no_grad()
def segment(image):
    W0, H0 = image.size
    scale = min(1.0, MAX_SIDE / max(W0, H0))
    small = image.resize((max(1,int(W0*scale)), max(1,int(H0*scale)))) if scale < 1.0 else image
    inputs = processor(images=small, return_tensors='pt').to(device)
    logits = model(**inputs).logits
    seg_small = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
    del logits, inputs
    return np.array(Image.fromarray(seg_small).resize((W0, H0), Image.NEAREST))

def make_comparison(image, seg, alpha=0.45):
    orig = np.array(image)
    overlay = ((1-alpha)*orig + alpha*PALETTE[seg]).astype(np.uint8)
    bar = 34
    H, W = orig.shape[:2]
    canvas = Image.new('RGB', (W*2 + 12, H + bar), (20, 20, 20))
    canvas.paste(Image.fromarray(orig), (0, bar))
    canvas.paste(Image.fromarray(overlay), (W + 12, bar))
    d = ImageDraw.Draw(canvas)
    d.text((8, 9), 'ORIGINAL', fill=(255,255,255))
    d.text((W + 20, 9), 'SEGMENTATION (alpha=%.2f)' % alpha, fill=(255,255,255))
    return canvas

input_dir = 'aerial_images'
output_dir = 'results'
os.makedirs(output_dir, exist_ok=True)

images = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]

for img_name in images:
    print(f'Processing {img_name}...')
    img_path = os.path.join(input_dir, img_name)
    img = Image.open(img_path).convert('RGB')
    seg = segment(img)
    comp = make_comparison(img, seg)
    out_path = os.path.join(output_dir, f'{os.path.splitext(img_name)[0]}_comparison.png')
    comp.save(out_path)
    print(f'Saved {out_path}')

print('Done!')
