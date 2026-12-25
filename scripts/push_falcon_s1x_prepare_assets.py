#!/usr/bin/env python3
"""Generate S1X's SIM-only, mass-preserving compact-pusher URDF variant."""
from __future__ import annotations
import argparse, hashlib, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]; FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
G1=FALCON/'humanoidverse/data/robots/g1'; URDF=G1/'g1_29dof_fakehand.urdf'
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),str(FALCON)]
def digest(path):
 h=hashlib.sha256();
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); a=p.parse_args(); root=a.run_root.resolve()/'m2_adapter'; root.mkdir(parents=True,exist_ok=True)
 import trimesh
 import cp2c_rigid_box_precontact_geometry_sanity as cp2c
 from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
 from scipy.spatial import ConvexHull
 raw,physical,provenance=physical_palmar_frame_payload(); palms=cp2c.load_calibrated_palms(raw); records={}; pad_paths={}
 for side in ('left','right'):
  surface=np.asarray(cp2c.surface_vertices(palms[side]),dtype=float); R=np.asarray(physical[side]['rotation'],dtype=float); off=np.asarray(physical[side]['offset'],dtype=float); local=(surface-off)@R; front=local[:,0].max(); band=local[local[:,0]>=front-.010,1:]; area=float(ConvexHull(band).volume)
  support=np.mean(surface[np.abs(local[:,0]-front)<=5e-4],axis=0)
  source=G1/'meshes'/f'{side}_G1_EE_pad.STL'; mesh=trimesh.load_mesh(source,process=False); leading=mesh.vertices[np.abs(mesh.vertices[:,0]-mesh.vertices[:,0].max())<=1e-6].mean(axis=0); pad_area=float(mesh.extents[1]*mesh.extents[2]); yz_scale=float(np.sqrt(area/pad_area)); scale=np.asarray((.50,yz_scale,yz_scale)); mesh.vertices=(mesh.vertices-leading)*scale[None,:]@R.T+support[None,:]
  out=root/f'{side}_compact_pusher.stl'; mesh.export(out); pad_paths[side]=out; records[side]={'original_pad_mesh':str(source),'generated_pad_mesh':str(out),'source_pad_front_area_m2':pad_area,'target_palmar_10mm_band_area_m2':area,'yz_scale':yz_scale,'x_scale':.50,'contact_center_link_m':support.tolist(),'normal_link':R[:,0].tolist(),'mesh_sha256':digest(out)}
 tree=ET.parse(URDF); xml=tree.getroot(); inertial={}
 for link in xml.findall('link'):
  name=link.attrib.get('name');
  if name not in ('left_rubber_hand','right_rubber_hand'): continue
  mass=link.find('inertial/mass').attrib['value']; inertia=link.find('inertial/inertia').attrib.copy(); inertial[name]={'mass_kg':float(mass),'inertia':inertia}
  side='left' if name.startswith('left') else 'right'
  for mesh_node in link.findall('.//mesh'): mesh_node.attrib['filename']=str(pad_paths[side])
 for mesh_node in xml.findall(".//mesh"):
  filename=mesh_node.attrib.get("filename", "")
  if filename and not Path(filename).is_absolute(): mesh_node.attrib["filename"]=str((URDF.parent/filename).resolve())
 out_urdf=root/"g1_29dof_compact_pusher.urdf"; tree.write(out_urdf,encoding="utf-8",xml_declaration=True)
 payload={'status':'PASS','HARDWARE_STATUS':'SIM_ONLY_ADAPTER_REQUIRED','source_urdf':str(URDF),'source_urdf_sha256':digest(URDF),'m2_urdf':str(out_urdf),'m2_urdf_sha256':digest(out_urdf),'contact_interface':'flat compact pusher pad; only distal visual/collision mesh replaced','inertial_preserved':inertial,'pads':records,'friction':'inherited from the same box contact material; no pad-specific friction override','arm_joint_chain':'unchanged 29D fixed wrist interface','forbidden_shortcuts':['no distal mass reduction','no inertia edit','no point fist','no finger/hand-edge collision mesh'] ,'palmar_frame_provenance':provenance}
 (root/'s1x_m2_adapter_manifest.json').write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); print('S1X_M2_ASSET=PASS')
if __name__=='__main__': main()
