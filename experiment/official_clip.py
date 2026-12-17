"""Pinned official Dr-Splat operators, adapted only to independent pre-joint banks."""
import ast,math,dataclasses
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple,Type
import numpy as np
import torch,torchvision,open_clip
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / Path(os.environ.get('SCARGS_DR_SPLAT', 'checkpoints/Dr-Splat')).expanduser()
WEIGHTS = ROOT / Path(os.environ.get('SCARGS_OPENCLIP_WEIGHTS', 'checkpoints/open_clip_model.safetensors')).expanduser()

def functions(path,names,namespace):
 tree=ast.parse(path.read_text()); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 assert len(nodes)==len(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
 return [namespace[n] for n in names]

def encoder():
 path=OFFICIAL/'preprocessing.py';tree=ast.parse(path.read_text())
 nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['OpenCLIPNetwork','OpenCLIPNetworkConfig']]
 ns=dict(torch=torch,nn=nn,np=np,torchvision=torchvision,open_clip=open_clip,dataclass=dataclasses.dataclass,field=dataclasses.field,Tuple=Tuple,Type=Type,__name__=__name__)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
 cfg=ns['OpenCLIPNetworkConfig']();cfg.clip_model_pretrained=str(WEIGHTS)
 return ns['OpenCLIPNetwork'](cfg),functions(path,['get_seg_img','pad_img'],dict(np=np))

def count_renderer():
 from diff_gaussian_rasterization import GaussianRasterizer,GaussianRasterizationSettings
 ns=dict(torch=torch,math=math,GaussianModel=object,GaussianRasterizer=GaussianRasterizer,GaussianRasterizationSettings=GaussianRasterizationSettings)
 return functions(OFFICIAL/'gaussian_renderer/__init__.py',['count_render'],ns)[0]

def camera(frame):
 w,h=frame.width,frame.height;fx,fy,cx,cy=frame.K[0,0],frame.K[1,1],frame.K[0,2],frame.K[1,2]
 view=torch.tensor(frame.cv_c2w,device='cuda').inverse().T.contiguous();near,far=.05,100.
 proj=torch.zeros(4,4,device='cuda');proj[0,0]=2*float(fx)/w;proj[1,1]=2*float(fy)/h
 proj[0,2]=(2*float(cx)+1)/w-1;proj[1,2]=(2*float(cy)+1)/h-1
 proj[2,2]=far/(far-near);proj[2,3]=-far*near/(far-near);proj[3,2]=1
 return SimpleNamespace(FoVx=2*math.atan(w/(2*fx)),FoVy=2*math.atan(h/(2*fy)),image_height=h,image_width=w,world_view_transform=view,full_proj_transform=(view@proj.T).contiguous(),camera_center=torch.tensor(frame.cv_c2w[:3,3],device='cuda'))

def count_frame(fn,attrs,frame):
 pc=SimpleNamespace(get_xyz=attrs['means'],get_opacity=attrs['opacities'][:,None],get_scaling=attrs['scales'],get_rotation=attrs['quats'],active_sh_degree=0)
 return fn(camera(frame),pc,SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,debug=False),torch.zeros(3,device='cuda'),override_color=attrs['colors'])
