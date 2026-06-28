import argparse
from pathlib import Path
import os
import torch
import torch.nn as nn
from PIL import Image
from os.path import basename, splitext
from torchvision import transforms
from torchvision.utils import save_image
import models.transformer as transformer
import models.StyTR as StyTR
from collections import OrderedDict

def content_transform():
    return transforms.Compose([
        transforms.Resize(256),  
        transforms.ToTensor()
    ])

def style_transform():
    return transforms.Compose([
        transforms.Resize(256),  
        transforms.ToTensor()
    ])

parser = argparse.ArgumentParser()
# Basic options
parser.add_argument('--content', type=str, help='File path to the content image')
parser.add_argument('--content_dir', type=str, help='Directory path to a batch of content images')
parser.add_argument('--style', type=str, help='File path to the style image (or multiple styles comma-separated)')
parser.add_argument('--style_dir', type=str, help='Directory path to a batch of style images')
parser.add_argument('--output', type=str, default='output', help='Directory to save the output image(s)')
parser.add_argument('--vgg', type=str, default='/root/autodl-tmp/data/StyTR-2-main/experiments/vgg_normalised.pth')
parser.add_argument('--model_path', type=str, default='')  
args = parser.parse_args()

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
output_path = args.output
save_ext = '.jpg'

if args.content:
    content_paths = [Path(args.content)]
else:
    content_dir = Path(args.content_dir)
    content_paths = sorted([f for f in content_dir.glob('*')])

if args.style:
    style_paths = [Path(args.style)]
else:
    style_dir = Path(args.style_dir)
    style_paths = sorted([f for f in style_dir.glob('*')])

os.makedirs(output_path, exist_ok=True)

network = torch.load(args.model_path, map_location='cpu')  
network.eval().to(device)  
content_tf = content_transform()
style_tf = style_transform()

for content_path, style_path in zip(content_paths, style_paths):
    print(f"[INFO] Stylizing {content_path.name} with {style_path.name}")

    content_img = Image.open(content_path).convert("RGB")
    style_img = Image.open(style_path).convert("RGB")

    content_tensor = content_tf(content_img).unsqueeze(0).to(device)  
    style_tensor = style_tf(style_img).unsqueeze(0).to(device)         

    with torch.no_grad():
        output = network(content_tensor, style_tensor) 
        output = output.clamp(0, 1).cpu()  

    out_name = os.path.join(output_path, f"{splitext(basename(content_path))[0]}{save_ext}")
    save_image(output, out_name)

print(f"[DONE] All stylized images saved to {output_path}")
