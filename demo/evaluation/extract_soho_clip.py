"""Extract frozen local CLIP features; only model weights are downloaded."""
import os
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('HF_HOME','/private/tmp/pace_soho_huggingface')
import sys
sys.path.append('/private/tmp/pace_soho_vision_deps')
import numpy as np
import torch
from PIL import Image,ImageOps
from soho_visual_data import ROOT,OUT,prepare,read,save,digest


def main():
    prepare()
    if (OUT/'clip_features.npz').exists():print('Frozen CLIP feature artifact already exists.',flush=True);return
    from transformers import CLIPVisionModelWithProjection
    torch.set_num_threads(4)
    name='openai/clip-vit-base-patch32'
    model=CLIPVisionModelWithProjection.from_pretrained(name,cache_dir='/private/tmp/pace_soho_models',use_safetensors=False)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    model=model.eval().to(device);images=read(OUT/'images.json');ids=sorted(images)
    print('Local image extraction device:',device,flush=True)
    entries=[(b,img) for b in ids for img in images[b]];vectors=[]
    mean=np.array([.48145466,.4578275,.40821073],dtype=np.float32)[None,None,:]
    std=np.array([.26862954,.26130258,.27577711],dtype=np.float32)[None,None,:]
    for start in range(0,len(entries),16):
        batch=[]
        for b,img in entries[start:start+16]:
            p=ROOT/img['file'];assert digest(p)==img['sha256']
            with Image.open(p) as im:
                # CLIP resize shortest edge to 224, then centre crop, bicubic, RGB.
                im=ImageOps.exif_transpose(im).convert('RGB');w,h=im.size
                im=im.resize((224,int(h*224/w)) if w<h else (int(w*224/h),224),Image.Resampling.BICUBIC)
                w,h=im.size;left=(w-224)//2;top=(h-224)//2
                im=im.crop((left,top,left+224,top+224));a=(np.asarray(im,dtype=np.float32)/255-mean)/std
                batch.append(a.transpose(2,0,1))
        with torch.inference_mode():
            out=model(pixel_values=torch.from_numpy(np.stack(batch)).to(device)).image_embeds
            out=out/out.norm(dim=1,keepdim=True);vectors.extend(out.cpu().numpy())
        print('Extracted',min(start+16,len(entries)),'/',len(entries),flush=True)
    vectors=np.array(vectors);by_block=[]
    for b in ids:
        indices=[i for i,(key,_) in enumerate(entries) if key==b];v=vectors[indices].mean(axis=0);v/=max(np.linalg.norm(v),1e-12);by_block.append(v)
    np.savez_compressed(OUT/'clip_features.npz',ids=np.array(ids),x=np.array(by_block),image_vectors=vectors,
                        image_files=np.array([img['file'] for _,img in entries]))
    config=model.config
    save(OUT/'vision_provenance.json',{'model':name,'revision':getattr(config,'_commit_hash',None),'model_frozen':True,'device':device,
                                     'image_count':len(entries),'blocks':len(ids),'embedding_dimensions':vectors.shape[1],
                                     'preprocessing':'RGB, bicubic shortest edge 224, center crop 224, official CLIP channel mean/std',
                                     'photos_uploaded':False})
    print('Saved frozen visual features',flush=True)

if __name__=='__main__':main()
