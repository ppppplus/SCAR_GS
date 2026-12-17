"""Physical one-DOF joint refinement initialized only from learned motion.

Revolute axes have zero screw pitch; prismatic joints have zero rotation.
The axis reference point is the closest point on the line to the canonical part center.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .geometry import dq_translation, rotation_matrix, axis_quaternion, make_dq, qapply


class PhysicalJoints(nn.Module):
    def __init__(self, learned, points, rotation_threshold_deg=1.):
        super().__init__()
        self.register_buffer('active', learned.active.detach().clone())
        n = len(self.active)
        device = learned.real.device
        dtype = learned.real.dtype
        axes = torch.zeros((n,3), device=device, dtype=dtype)
        axes[:,2] = 1
        centers = torch.zeros_like(axes)
        offsets = torch.zeros_like(axes)
        angles = torch.zeros(n, device=device, dtype=dtype)
        distances = torch.zeros_like(angles)
        kinds = torch.zeros(n, device=device, dtype=torch.bool)
        removed_pitch = torch.zeros_like(angles)
        with torch.no_grad():
            for j in torch.where(self.active)[0].tolist():
                if j not in points or len(points[j])<3:
                    raise ValueError('An active joint requires observed dynamic support')
                q,d = learned.transform(j)
                if q[0]<0:
                    q,d = -q,-d
                t = dq_translation(q,d)
                angle = 2*torch.atan2(q[1:].norm(),q[0])
                centers[j] = points[j].mean(0)
                if torch.rad2deg(angle)>=rotation_threshold_deg:
                    kinds[j] = True
                    axis = F.normalize(q[1:],dim=0)
                    axial = axis.dot(t)
                    matrix = torch.eye(3,device=device,dtype=dtype)-rotation_matrix(q)+torch.outer(axis,axis)
                    pivot = torch.linalg.solve(matrix,t-axis*axial)
                    pivot = pivot+axis*axis.dot(centers[j]-pivot)
                    axes[j],offsets[j],angles[j],removed_pitch[j] = axis,pivot-centers[j],angle,axial
                else:
                    distance = t.norm()
                    if distance<1e-6:
                        raise ValueError('Translation direction is unidentifiable at zero motion')
                    axes[j],distances[j] = t/distance,distance
        self.register_buffer('revolute', kinds)
        self.register_buffer('centers', centers)
        self.register_buffer('base_axis', axes)
        self.register_buffer('initial_removed_axial_translation', removed_pitch)
        self.axis_delta = nn.Parameter(torch.zeros_like(axes))
        self.offset = nn.Parameter(offsets)
        self.angle = nn.Parameter(angles)
        self.distance = nn.Parameter(distances)
        self.rotation_threshold_deg = rotation_threshold_deg

    def axis(self,j):
        return F.normalize(self.base_axis[j]+self.axis_delta[j],dim=0,eps=1e-8)

    def pivot(self,j):
        axis = self.axis(j)
        return self.centers[j]+self.offset[j]-axis*axis.dot(self.offset[j])

    def transform(self,j,progress=1.):
        axis = self.axis(j)
        if self.revolute[j]:
            q = axis_quaternion(axis,self.angle[j]*progress)
            pivot = self.pivot(j)
            return make_dq(q,pivot-qapply(q,pivot))
        q = axis.new_tensor([1.,0.,0.,0.])
        return make_dq(q,axis*self.distance[j]*progress)

    @torch.no_grad()
    def bake(self,learned):
        for j in torch.where(self.active)[0].tolist():
            q,d = self.transform(j)
            learned.real[j].copy_(q)
            learned.dual[j].copy_(d)
            learned.active[j] = True

    @torch.no_grad()
    def export(self):
        rows = []
        for j in torch.where(self.active)[0].tolist():
            q,d = self.transform(j)
            axis = self.axis(j)
            row = {'part_id':j, 'type':'revolute' if self.revolute[j] else 'prismatic',
                   'axis':axis.tolist(), 'dq_real':q.tolist(), 'dq_dual':d.tolist(),
                   'translation_m':dq_translation(q,d).tolist(), 'unit':'meters, radians',
                   'coordinate_frame':'original dataset world',
                   'type_source':f'observation-trained motion threshold {self.rotation_threshold_deg} deg; fixed during refinement',
                   'physical_constraint':'zero pitch rotation' if self.revolute[j] else 'zero rotation translation'}
            if self.revolute[j]:
                row.update(pivot=self.pivot(j).tolist(), angle_rad=float(self.angle[j]),
                           angle_deg=math.degrees(float(self.angle[j])), axial_translation_m=float(axis.dot(dq_translation(q,d))),
                           pivot_definition='point on the axis nearest the initial canonical dynamic-part center')
            else:
                row.update(pivot=None,distance_m=float(self.distance[j]))
            rows.append(row)
        return rows
