"""Offline video annotation. No steering hardware or vehicle integration."""
import argparse
from pathlib import Path
import cv2,pandas as pd
from pipeline import detect,W,H

def process_video(input_path,output_path):
    source=Path(input_path); dest=Path(output_path)
    if not source.is_file(): raise FileNotFoundError(source)
    if source.resolve()==dest.resolve(): raise ValueError('Input and output must differ')
    dest.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(source)); out=None; rows=[]
    try:
        if not cap.isOpened(): raise ValueError('Unreadable video')
        fps=cap.get(cv2.CAP_PROP_FPS) or 15
        if not 0<fps<=240: fps=15
        out=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*'mp4v'),fps,(W,H))
        if not out.isOpened(): raise RuntimeError('Cannot create output video')
        while True:
            ok,frame=cap.read()
            if not ok: break
            r=detect(frame); out.write(r['annotated'])
            rows.append(dict(frame=len(rows),lane_available=r['valid'],center=r['center'],marker_detected=r['marker']))
        if not rows: raise ValueError('No readable video frames')
    finally:
        cap.release()
        if out is not None: out.release()
    df=pd.DataFrame(rows); df.to_csv(dest.with_suffix('.csv'),index=False); return df

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    print(process_video(a.input,a.output).head())
