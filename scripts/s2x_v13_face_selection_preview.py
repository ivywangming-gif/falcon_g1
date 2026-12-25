#!/usr/bin/env python3
"""Static, simulator-free preview of V13 goal-conditioned box-face targets."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import cv2
import numpy as np
from s2x_v13_face_geometry import select_push_face, contact_and_precontact_points

CASES = {
    "FRONT": (3.0, 0.0),
    "LEFT30": (3.0*math.cos(math.radians(30)), 3.0*math.sin(math.radians(30))),
    "RIGHT30": (3.0*math.cos(math.radians(-30)), 3.0*math.sin(math.radians(-30))),
    "LEFT90": (0.0, 3.0),
    "RIGHT90": (0.0, -3.0),
}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--reach',type=float,default=.3273992624769213); ap.add_argument('--margin-tangent',type=float,default=.05); ap.add_argument('--margin-vertical',type=float,default=.05); args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    box=np.array([1.8,0.,.4]); q=(1.,0.,0.,0.); allmeta={}; canvas=np.full((700,1100,3),245,np.uint8)
    xmin,xmax,ymin,ymax=-.5,3.8,-2.2,2.2
    def px(p): return (int((float(p[0])-xmin)/(xmax-xmin)*1040+30), int((ymax-float(p[1]))/(ymax-ymin)*640+30))
    for i,(name,goal) in enumerate(CASES.items()):
        sel=select_push_face(box,q,goal,(1.4,.7,.8),args.margin_tangent,args.margin_vertical); pc,pp=contact_and_precontact_points(sel,args.reach,.15)
        allmeta[name]={**sel.as_dict(),'p_contact_world':pc.tolist(),'p_pre_world':pp.tolist(),'reach_m':args.reach}
        # draw six small panels in one image
        col=i%3; row=i//3; ox=col*365; oy=row*330
        def pxi(p):
            x,y=px(p); return (x//3+ox,y//3+oy)
        b0=pxi((1.1,-.35)); b1=pxi((2.5,.35)); cv2.rectangle(canvas,b0,b1,(100,70,25),-1)
        # patch corners in world using tangent and vertical projected to XY
        fc=np.array(sel.face_center_world); n=np.array(sel.normal_world); t=np.array(sel.tangent_world); # XY patch
        c0=fc-t*sel.patch_half_extent_tangent_m; c1=fc+t*sel.patch_half_extent_tangent_m
        cv2.line(canvas,pxi(c0),pxi(c1),(0,220,0),4)
        cv2.circle(canvas,pxi(pc),7,(255,0,0),-1); cv2.circle(canvas,pxi(pp),7,(0,140,255),-1)
        cv2.arrowedLine(canvas,pxi(fc),pxi(fc+n*.18),(0,0,255),2,tipLength=.25)
        cv2.circle(canvas,pxi(goal),6,(0,0,255),-1)
        cv2.putText(canvas,f'{name}: face={sel.selected_face}',(ox+8,oy+22),cv2.FONT_HERSHEY_SIMPLEX,.52,(20,20,20),1)
        cv2.putText(canvas,'red=goal blue=p_contact orange=p_pre green=patch',(ox+8,oy+45),cv2.FONT_HERSHEY_SIMPLEX,.36,(20,20,20),1)
    cv2.imwrite(str(args.out/'FACE_SELECTION_TOPDOWN.png'),canvas)
    for name,goal in CASES.items():
        # individual crop from a fresh panel for easy review
        img=np.full((500,600,3),245,np.uint8); xmin,xmax,ymin,ymax=-.5,3.8,-2.2,2.2
        def p(p): return (int((float(p[0])-xmin)/(xmax-xmin)*560+20),int((ymax-float(p[1]))/(ymax-ymin)*460+20))
        sel=select_push_face(box,q,goal,(1.4,.7,.8),args.margin_tangent,args.margin_vertical); pc,pp=contact_and_precontact_points(sel,args.reach,.15); fc=np.array(sel.face_center_world); n=np.array(sel.normal_world); t=np.array(sel.tangent_world)
        cv2.rectangle(img,p((1.1,-.35)),p((2.5,.35)),(100,70,25),-1); cv2.line(img,p(fc-t*sel.patch_half_extent_tangent_m),p(fc+t*sel.patch_half_extent_tangent_m),(0,220,0),5); cv2.circle(img,p(pc),8,(255,0,0),-1); cv2.circle(img,p(pp),8,(0,140,255),-1); cv2.arrowedLine(img,p(fc),p(fc+n*.18),(0,0,255),3,tipLength=.25); cv2.circle(img,p(goal),8,(0,0,255),-1); cv2.putText(img,f'{name} selected={sel.selected_face}',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(20,20,20),2); cv2.imwrite(str(args.out/f'{name}_FACE_SELECTION_TOPDOWN.png'),img)
    (args.out/'FACE_SELECTION_GEOMETRY.json').write_text(json.dumps({'box_center':box.tolist(),'box_dims_m':[1.4,.7,.8],'margin_tangent_m':args.margin_tangent,'margin_vertical_m':args.margin_vertical,'base_to_pusher_normal_reach_m':args.reach,'cases':allmeta},indent=2)+'\n')
    print(json.dumps({'out':str(args.out),'cases':list(CASES),'reach_m':args.reach},indent=2))
if __name__=='__main__': main()
