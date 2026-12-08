"""Educational synthetic-road perception; no hardware interfaces."""
import cv2
import numpy as np
from dataclasses import dataclass

W,H=480,270
SRC=np.float32([[185,105],[295,105],[465,269],[15,269]])
DST=np.float32([[0,0],[479,0],[479,269],[0,269]])
LOOK=210

def transform():
    return cv2.getPerspectiveTransform(SRC,DST)

def check_frame(frame):
    if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or frame.size==0 or frame.dtype!=np.uint8:
        raise ValueError('Expected a nonempty uint8 BGR image')
    return cv2.resize(frame,(W,H))

def detect(frame):
    frame=check_frame(frame)
    matrix=transform()
    bird=cv2.warpPerspective(frame,matrix,(W,H))
    gray=cv2.cvtColor(bird,cv2.COLOR_BGR2GRAY)
    # White markings: brightness relative to road, low saturation; ignore colored props.
    hsv=cv2.cvtColor(bird,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(0,0,95),(179,65,255))
    edges=cv2.Canny(cv2.GaussianBlur(cv2.bitwise_and(gray,gray,mask=mask),(5,5),0),35,90)
    edges[:8]=0; edges[-8:]=0; edges[:,:12]=0; edges[:,-12:]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=24,maxLineGap=22)
    groups=[[],[]]
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0,:]:
            dy=y2-y1
            if abs(dy)<18 or abs(x2-x1)>0.35*abs(dy): continue
            x=float(x1+(LOOK-y1)*(x2-x1)/dy)
            if not 25<x<W-25: continue
            groups[int(x>=W/2)].append(x)
    left,right=[float(np.median(g)) if g else None for g in groups]
    valid=left is not None and right is not None and 155<=right-left<=325
    center=(left+right)/2 if valid else None
    # Synthetic orange marker perception only, not general object detection.
    orange=cv2.inRange(hsv,(5,120,100),(25,255,255))
    orange=cv2.morphologyEx(orange,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(orange,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[cv2.boundingRect(c) for c in contours if cv2.contourArea(c)>150]
    out=bird.copy()
    if valid:
        cv2.line(out,(int(left),0),(int(left),H-1),(0,255,0),2)
        cv2.line(out,(int(right),0),(int(right),H-1),(0,255,0),2)
        cv2.circle(out,(int(center),LOOK),6,(255,255,0),-1)
    for x,y,w,h in boxes: cv2.rectangle(out,(x,y),(x+w,y+h),(0,0,255),2)
    annotated=frame.copy()
    overlay=cv2.warpPerspective(out,np.linalg.inv(matrix),(W,H))
    polygon=np.zeros((H,W),np.uint8); cv2.fillConvexPoly(polygon,SRC.astype(int),255)
    blended=cv2.addWeighted(frame,.45,overlay,.55,0)
    annotated[polygon>0]=blended[polygon>0]
    status='Lane estimate available' if valid else 'Lane unavailable - abstain'
    cv2.putText(annotated,status,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(annotated,'SIMULATION | marker: '+str(bool(boxes)),(10,47),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    return dict(valid=valid,center=center,left=left,right=right,marker=bool(boxes),annotated=annotated,bird=out,edges=edges)

@dataclass
class PID:
    kp:float=1.25; ki:float=.12; kd:float=.18; limit:float=1.0
    integral:float=0.; previous:float|None=None
    def step(self,error,dt):
        if not np.isfinite(dt) or dt<=0: raise ValueError('dt must be positive')
        if error is None:
            self.integral=0.; self.previous=None
            return None
        if not np.isfinite(error): raise ValueError('Invalid error')
        self.integral=float(np.clip(self.integral+error*dt,-1,1))
        derivative=0 if self.previous is None else (error-self.previous)/dt
        self.previous=error
        return float(np.clip(self.kp*error+self.ki*self.integral+self.kd*derivative,-self.limit,self.limit))
