"""Evaluate synthetic clips and an abstract lateral-control simulation."""
from pathlib import Path
import time,json
import cv2,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,precision_score,recall_score
from pipeline import detect,PID
from make_demo import scene,generate,ROOT
from run_video import process_video
OUT=ROOT/'outputs'

def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/name,dpi=130); plt.close(fig)

def simulate():
    rows=[]; dt=.1
    for enabled in (False,True):
        pid=PID(); offset=0.45
        for i in range(100):
            # Abstract normalized point dynamics, not a physical vehicle model.
            r=detect(scene(-100*offset,'clear',False,i,i))
            error=None if not r['valid'] else (r['center']-240)/100
            u=pid.step(error,dt) if enabled else 0.
            rows.append(dict(time=i*dt,mode='PID' if enabled else 'No control',offset=offset,command=u))
            if u is not None: offset+=dt*(.60*u+.025*np.sin(i*.12))
    return pd.DataFrame(rows)

def main():
    OUT.mkdir(exist_ok=True)
    if not (ROOT/'data/labels.csv').exists(): generate()
    labels=pd.read_csv(ROOT/'data/labels.csv'); results=[]; previews=[]
    for clip,truth in labels.groupby('clip',sort=False):
        start=time.perf_counter(); predicted=process_video(ROOT/'data'/clip,OUT/('annotated_'+clip)); elapsed=time.perf_counter()-start
        if len(predicted)!=len(truth): raise ValueError('Frame count mismatch')
        merged=truth.merge(predicted,on='frame',suffixes=('_truth','_pred'),validate='one_to_one')
        merged['abs_error_px']=abs(merged.center_pred-merged.center_truth).where(merged.both_visible & merged.lane_available)
        merged['processing_fps']=len(merged)/elapsed; results.append(merged)
        cap=cv2.VideoCapture(str(ROOT/'data'/clip)); cap.set(cv2.CAP_PROP_POS_FRAMES,15); ok,frame=cap.read(); cap.release()
        if ok:
            r=detect(frame); previews.append((clip,r))
    df=pd.concat(results,ignore_index=True); df.to_csv(OUT/'frame_results.csv',index=False)
    summary=df.groupby('clip').agg(frames=('frame','size'),lane_availability=('lane_available','mean'),center_mae_px=('abs_error_px','mean'),processing_fps=('processing_fps','first')); summary.to_csv(OUT/'clip_summary.csv')
    cm=confusion_matrix(df.marker,df.marker_detected,labels=[False,True]); visible=df.both_visible
    sim=simulate(); sim.to_csv(OUT/'pid_simulation.csv',index=False)
    metrics=dict(frames=len(df),visible_frames=int(visible.sum()),visible_lane_detection_rate=float(df.loc[visible,'lane_available'].mean()),missing_lane_abstention_rate=float((~df.loc[~visible,'lane_available']).mean()),center_mae_px=float(df.abs_error_px.mean()),marker_precision=float(precision_score(df.marker,df.marker_detected,zero_division=0)),marker_recall=float(recall_score(df.marker,df.marker_detected,zero_division=0)),marker_confusion_matrix=cm.tolist(),pid_final_abs_offset=float(abs(sim[sim['mode']=='PID'].offset.iloc[-1])),baseline_final_abs_offset=float(abs(sim[sim['mode']=='No control'].offset.iloc[-1])))
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,axes=plt.subplots(len(previews),3,figsize=(10,10));
    for axrow,(clip,r) in zip(axes,previews):
        for ax,key in zip(axrow,['annotated','bird','edges']):
            ax.imshow(r[key] if key=='edges' else cv2.cvtColor(r[key],cv2.COLOR_BGR2RGB),cmap='gray' if key=='edges' else None); ax.set_title(clip+' | '+key,fontsize=8); ax.axis('off')
    save(fig,'01_pipeline_examples.png')
    fig,ax=plt.subplots(figsize=(7,3.5)); (summary.lane_availability*100).plot.bar(ax=ax); ax.set(ylabel='Available (%)',ylim=(0,110),title='Lane availability by synthetic scenario'); ax.tick_params(axis='x',rotation=20); save(fig,'02_lane_availability.png')
    fig,ax=plt.subplots(figsize=(7,3.5)); summary.center_mae_px.dropna().plot.bar(ax=ax); ax.set(ylabel='MAE (bird-view pixels)',title='Lane-center error on visible detected frames'); ax.tick_params(axis='x',rotation=20); save(fig,'03_center_error.png')
    fig,ax=plt.subplots(figsize=(4,3.5)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Absent','Present'],yticklabels=['Absent','Present'],xlabel='Predicted',ylabel='Actual',title='Synthetic orange-marker confusion matrix');
    for (i,j),n in np.ndenumerate(cm): ax.text(j,i,str(n),ha='center',va='center',color='white' if n>cm.max()/2 else 'black')
    save(fig,'04_marker_confusion.png')
    fig,ax=plt.subplots(figsize=(7,3.5));
    for mode,g in sim.groupby('mode'): ax.plot(g.time,g.offset,label=mode)
    ax.axhline(0,linestyle='--'); ax.set(xlabel='Simulated time (s)',ylabel='Normalized offset',title='Abstract PID control simulation'); ax.legend(); save(fig,'05_pid_response.png')
    fig,ax=plt.subplots(figsize=(7,3.5)); g=sim[sim['mode']=='PID']; ax.plot(g.time,g.command); ax.set(xlabel='Simulated time (s)',ylabel='Normalized command',title='Simulated PID output (not a vehicle command)'); save(fig,'06_pid_command.png')
    print(json.dumps(metrics,indent=2)); return metrics
if __name__=='__main__': main()
