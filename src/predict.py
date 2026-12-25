"""Predict a single local RGB photograph without modifying the input."""
import argparse
from pathlib import Path
import torch
from PIL import Image,ImageOps
import numpy as np
from formal import restore
import formal
from extend import ALL as groups, SEEDS, folder
from images import colors,size


def prepare(photo, device):
    # Match training letterbox, correcting camera orientation before resizing.
    im=ImageOps.exif_transpose(photo).convert('RGB')
    scale=min(w/h for w,h in zip(size,im.size))
    width,height=[round(x*scale) for x in im.size]
    x,y=(size[0]-width)//2,(size[1]-height)//2
    frame=Image.new('RGB',size)
    frame.paste(im.resize((width,height),Image.Resampling.BILINEAR),(x,y))
    a=torch.tensor(np.array(frame),device=device).float()/255
    mean=torch.tensor([.485,.456,.406],device=device)
    std=torch.tensor([.229,.224,.225],device=device)
    return im,((a-mean)/std).permute(2,0,1)[None],(x,y,x+width,y+height)


@torch.inference_mode()
def predict(path,group,output,device):
    extra=group in ('A7','adaptive')
    model_group='A3' if extra else group
    trained=formal.root/model_group/'best.pt'
    weights=Path('weights')/f'{model_group}_seed42.pt'
    checkpoint=trained if trained.exists() or formal.root!=folder(42) else weights
    if not checkpoint.is_file():
        raise SystemExit(f'Missing weights. Train {model_group} or see README.md for the team package.')
    print('Checkpoint:',checkpoint,'Device:',device)
    net,epoch=restore(model_group,device,checkpoint)
    im,tensor,box=prepare(Image.open(path),device)
    if extra:
        import json
        from a7 import exponent
        formal.mean=tensor.new_tensor([.485,.456,.406])
        formal.std=tensor.new_tensor([.229,.224,.225])
        ref=torch.tensor(json.loads(Path('runs/a7/reference.json').read_text()),device=device)
        rgb=(tensor.permute(0,2,3,1)*formal.std+formal.mean).clamp(0,1)
        left,top,right,bottom=box
        e=exponent(rgb[:,top:bottom,left:right],ref)
        corrected=((rgb.pow(e[:,None,None,None])-formal.mean)/formal.std).permute(0,3,1,2)
        logits=net(corrected) if group=='adaptive' else net(tensor)+net(corrected.flip(3)).flip(3)
        print('exponent',e.item())
    else:
        logits=net(tensor)
    pred=logits.argmax(1)[0].byte().cpu().numpy()
    mask=Image.fromarray(pred).crop(box).resize(im.size,Image.Resampling.NEAREST)
    color=Image.fromarray(colors[np.array(mask)])
    output.mkdir(parents=True,exist_ok=True)
    prefix=output/(path.stem+'_'+group)
    for suffix,img in [('ids',mask),('color',color),('overlay',Image.blend(im,color,.45))]:
        img.save(prefix.with_name(prefix.name+'_'+suffix+'.png'))
    print(group,epoch,im.size,prefix)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image',type=Path)
    parser.add_argument('--group',choices=groups+('adaptive','A7','PairCE','A8','A9'),default='A9')
    parser.add_argument('--output',type=Path,default=Path('runs/predictions'))
    parser.add_argument('--seed',type=int,choices=SEEDS,default=42)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    if not args.image.is_file():
        parser.error(f'Missing input file: {args.image}')
    formal.root=folder(args.seed)
    if args.seed!=42:
        args.output=args.output/str(args.seed)
    predict(args.image,args.group,args.output,args.device)
