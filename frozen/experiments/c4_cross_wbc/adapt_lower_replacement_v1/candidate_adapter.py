"""Explicit immutable lower replacement. Imports each source into its own namespace.

No original module, file, weights, observer, PD, upper targets or physics are changed.
`install_candidate` changes only the named adapter attribute on the caller module.
"""
from __future__ import annotations
import copy,hashlib,importlib.util,json,pathlib,sys,types
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).resolve().parent
MANIFEST=HERE/'CANDIDATES.json'
_CACHE={}
def _sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()
def _manifest():
 expected=(HERE/'freeze/CANDIDATES.sha256').read_text().split()[0]
 if _sha(MANIFEST)!=expected:raise RuntimeError('CANDIDATES manifest identity changed')
 return json.loads(MANIFEST.read_text())
def get_candidate(candidate_id):
 d=_manifest()
 if candidate_id not in d['candidates']:raise ValueError(f'Unknown candidate: {candidate_id}')
 return copy.deepcopy(d['candidates'][candidate_id])
def verify_candidate(candidate_id):
 d=_manifest();c=get_candidate(candidate_id)
 for key,f in {**d['shared_frozen'],**c['files']}.items():
  if _sha(f['path'])!=f['sha256']:raise RuntimeError(f'Frozen identity mismatch: {candidate_id}/{key}: {f["path"]}')
 return c

def adapter_class(candidate_id):
 if candidate_id in _CACHE:return _CACHE[candidate_id]
 c=verify_candidate(candidate_id);d=_manifest()
 path=d['shared_frozen']['adapter_source']['path']
 name='_adapt_lower_replacement_isolated_'+candidate_id
 spec=importlib.util.spec_from_file_location(name,path)
 module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
 module.EXPORT=pathlib.Path(c['onnx_path']);module.CHECKPOINT_SHA=c['checkpoint_sha256']
 module.ONNX_SHA=c['onnx_sha256'];module.CONFIG_SHA=c['json_sha256']
 parent=module.AdaptAdapter
 class FrozenCandidateAdapter(parent):
  def __init__(self,plant,seed,*,observer_dynamics='native'):
   if observer_dynamics!='native':raise ValueError('Replacement comparison freezes native observer dynamics')
   super().__init__(plant,seed,observer_dynamics=observer_dynamics)
  def contract(self):
   contract=super().contract();contract['candidate']=c['label'];contract['replacement_candidate_id']=c['candidate_id']
   contract['replacement_checkpoint']=c['files']['checkpoint'];contract['new_lower_actor_updates']=c['new_lower_actor_updates']
   contract['candidate_manifest_sha256']=_sha(MANIFEST);contract['adapter_runtime_isolation']='candidate-specific imported module; no production source/global mutation'
   return contract
 FrozenCandidateAdapter.candidate_id=candidate_id
 FrozenCandidateAdapter.__name__='FrozenCandidateAdapter_'+candidate_id
 _CACHE[candidate_id]=FrozenCandidateAdapter
 return FrozenCandidateAdapter

def make_adapter(candidate_id,plant,seed,**kwargs):
 return adapter_class(candidate_id)(plant,seed,**kwargs)

def install_candidate(target_module,candidate_id,*,adapter_attribute='AdaptAdapter'):
 """Install candidate class into an explicit caller namespace; returns class.

 Example: install_candidate(runner.q2,'plus2000') when q2.AdaptAdapter is
 the actual construction site. It does NOT rewrite upstream ADAPT_SHA or
 EXPORT aliases; use get_candidate(id) for honest trace metadata/actor taps.
 """
 if not isinstance(target_module,types.ModuleType):raise TypeError('Expected explicit module object')
 cls=adapter_class(candidate_id);setattr(target_module,adapter_attribute,cls);return cls
