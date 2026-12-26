#!/usr/bin/env python3
"""Render a full anticipation/takeoff/flight/landing jump using the shared skinned rig."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"tools"))
import pose_viewer_3 as pose
import render_locomotion_capture as capture
from procedural_body import build_humanoid

W,H,FPS,COUNT=1100,1000,24,72
VERSION="v1.5"  # Android Maxim reference mesh and materials
def main():
    ctrl,cfg=pose.ControllerConfig(),pose.PoseConfig()
    state=pose.ControllerState()
    bind=pose.build_pose(state,ctrl,cfg)
    mesh=build_humanoid(bind)
    frames=[]
    for i in range(COUNT):
        pose.step_controller(state,ctrl,"Idle",None,1/FPS,i==3)
        pdata=pose.build_pose(state,ctrl,cfg)
        im=Image.new("RGB",(W,H),capture.BG)
        d=ImageDraw.Draw(im)
        d.text((W//2,36),"POSEWATCH  /  JUMP MECHANICS",font=capture.TITLE,fill=capture.TEXT,anchor="mm")
        d.text((W//2,70),"anticipation  •  takeoff  •  flight  •  impact  •  recovery",font=capture.SMALL,fill=capture.MUTED,anchor="mm")
        accent=(111,205,157)
        d.rounded_rectangle((24,108,W-24,H-30),radius=18,fill=capture.PANEL,outline=capture.GRID,width=2)
        # Keep vertical root displacement for jumping; only remove horizontal travel.
        from types import SimpleNamespace
        render_state=SimpleNamespace(position=np.array([state.position[0],0.0,state.position[2]],dtype=np.float64))
        capture.render_mesh(d,render_state,pdata,mesh,(40,128,W-40,H-46),accent)
        phase=("TAKEOFF" if not state.grounded and state.velocity[1]>0 else
               "FLIGHT" if not state.grounded else "LANDING / RECOVERY" if state.relax_timer>0 else "SETTLED")
        d.text((W//2,H-62),f"{phase}   •   vertical speed {state.velocity[1]:+.2f} m/s",font=capture.LABEL,fill=accent,anchor="mm")
        frames.append(im)
    out=ROOT/"captures"; out.mkdir(exist_ok=True)
    gif=out/f"jump-cycle-{VERSION}.gif"
    frames[0].save(gif,save_all=True,append_images=frames[1:],duration=round(1000/FPS),loop=0,optimize=True,disposal=2)
    frames[12].save(out/f"jump-cycle-{VERSION}-preview.png",optimize=True)
    # Compact visual review of anticipation, ascent, apex, descent and recovery.
    picks=[0,5,10,16,22,30,42,60]
    thumbs=[]
    for idx in picks:
        frame=frames[idx].copy(); frame.thumbnail((550,500),Image.Resampling.LANCZOS)
        thumbs.append((idx,frame))
    sheet=Image.new("RGB",(1100,4*534),(13,18,27)); sd=ImageDraw.Draw(sheet)
    for n,(idx,frame) in enumerate(thumbs):
        x=(n%2)*550; y=(n//2)*534
        sheet.paste(frame,(x,y+34))
        sd.text((x+12,y+8),f"JUMP CYCLE  •  FRAME {idx+1}/{COUNT}",fill=(235,240,248),font=capture.SMALL)
    sheet.save(out/f"jump-cycle-{VERSION}-contact-sheet.png",optimize=True)
    print(f"Rendered jump mechanics: {gif}")
if __name__=="__main__": main()
