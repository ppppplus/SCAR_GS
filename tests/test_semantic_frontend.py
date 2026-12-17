import numpy as np
import torch
from scargs.semantic_frontend import NEGATIVES, OBJECTS, PARTS, assign_regions,visible_pixels


def example():
 x=np.c_[np.arange(100)*.004,np.sin(np.arange(100))*.001,np.zeros(100)]
 clouds=[x,x+np.array([.5,0,0])]
 labels=[np.r_[np.zeros(40,dtype=np.int32),np.full(60,-1,dtype=np.int32)] for _ in range(2)]
 fields=[{'part_margin':torch.tensor(np.tile([.1,-1,-1],(100,1))), 'object_relevance':torch.tensor(np.tile([.8,-1,-1],(100,1)))} for _ in range(2)]
 evidence=[(np.full(100,3),np.zeros(100)) for _ in range(2)]
 proposals=[dict(part_id=0,initialization='features',R=np.eye(3).tolist(),t=[.5,0,0],inlier_indices=list(range(8)))]
 return clouds,labels,fields,evidence,proposals,clouds[0][:8],clouds[1][:8]


def test_semantics_extend_only_motion_supported_points():
 args=example();result,report=assign_regions(*args)
 assert all((r>=0).sum()>40 for r in result)
 assert report['classified_proposals'][0]['semantic_family']==0
 assert all(c['removed_dynamic']==0 for c in report['changes'])
 assert all(np.array_equal(r[:8],args[1][s][:8]) for s,r in enumerate(result))


def test_wrong_motion_does_not_get_rescued_by_correct_text():
 args=example();args[4][0]['t']=[0,2,0]
 result,_=assign_regions(*args)
 assert all(np.array_equal(r,args[1][s]) for s,r in enumerate(result))


def test_unknown_semantics_preserve_geometric_candidates():
 args=example()
 for f in args[2]:f['part_margin'].fill_(-1)
 result,_=assign_regions(*args)
 assert all(np.array_equal(r,args[1][s]) for s,r in enumerate(result))


def test_one_state_support_cannot_assign_semantic_identity():
 args=example();args[2][1]['part_margin'].fill_(-1)
 result,report=assign_regions(*args)
 assert report['classified_proposals'][0]['semantic_family']==-1
 assert all(np.array_equal(r,args[1][s]) for s,r in enumerate(result))


def test_uninitialized_geometry_hypothesis_not_used_as_true_pose():
 args=example();args[4][0]['initialization']='geometry'
 result,_=assign_regions(*args)
 assert all(np.array_equal(r,args[1][s]) for s,r in enumerate(result))


def test_dishwasher_and_microwave_are_positive_families():
 for appliance in ('microwave', 'dishwasher'):
  family=OBJECTS.index(f'a {appliance}')
  assert PARTS[family]==f'a photo of a {appliance} door'
  assert not any(appliance in query for query in NEGATIVES)
  args=example()
  for field in args[2]:
   field['part_margin']=torch.full((100,len(PARTS)),-1.)
   field['object_relevance']=torch.full((100,len(OBJECTS)),-1.)
   field['part_margin'][:,family]=.1
   field['object_relevance'][:,family]=.8
  labels,report=assign_regions(*args)
  assert report['classified_proposals'][0]['semantic_family']==family
  assert all((row>=0).sum()>40 for row in labels)
