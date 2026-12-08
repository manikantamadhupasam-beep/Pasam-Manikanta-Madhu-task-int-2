"""Generate original, labeled artificial scenes, not camera footage."""
from pathlib import Path
import cv2,numpy as np,pandas as pd
from pipeline import W,H,SRC,DST,transform
ROOT=Path(__file__).resolve().parent
FPS=15

def scene(offset=0,mode='clear',marker=False,phase=0,seed=0):
    rng=np.random.default_rng(seed)
    bird=np.full((H,W,3),48,np.uint8)
    for x in [int(120+offset),int(360+offset)]:
        if mode=='missing': continue
        if mode=='occluded' and x>W/2: continue
        if mode=='dashed':
            for y in range(-40+phase%40,H,60): cv2.line(bird,(x,y),(x,y+34),(235,235,235),7)
        else: cv2.line(bird,(x,0),(x,H-1),(235,235,235),7)
    if marker:
        x=int(240+offset); cv2.rectangle(bird,(x-15,120),(x+15,155),(0,140,255),-1)
    if mode=='dim': bird=(bird.astype(float)*.58).astype(np.uint8)
    noise=rng.normal(0,1.5,bird.shape[:2])[:,:,None]
    bird=np.clip(bird.astype(float)+noise,0,255).astype(np.uint8)
    frame=np.full((H,W,3),(70,105,75),np.uint8); frame[:105]=(135,115,85)
    road=cv2.warpPerspective(bird,np.linalg.inv(transform()),(W,H))
    roi=np.zeros((H,W),np.uint8); cv2.fillConvexPoly(roi,SRC.astype(int),255)
    frame[roi>0]=road[roi>0]
    return frame

def writer(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    out=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),FPS,(W,H))
    if not out.isOpened(): raise RuntimeError('MP4 writer unavailable')
    return out

def generate():
    rows=[]
    for k,mode in enumerate(['clear','dim','dashed','occluded','missing']):
        out=writer(ROOT/'data'/(mode+'.mp4'))
        try:
            for i in range(45):
                off=35*np.sin(2*np.pi*i/45+k*.5)
                mark=10<=i<27
                out.write(scene(off,mode,mark,i,1000*k+i))
                rows.append(dict(clip=mode+'.mp4',frame=i,center=(int(120+off)+int(360+off))/2,both_visible=mode not in ('missing','occluded'),marker=mark))
        finally: out.release()
    pd.DataFrame(rows).to_csv(ROOT/'data'/'labels.csv',index=False)
if __name__=='__main__': generate()
