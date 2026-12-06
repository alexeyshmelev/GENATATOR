"""Prepared full-output native ModernGENA AMT encoder, every role/state operation retained."""
from contextlib import contextmanager,ExitStack
from types import SimpleNamespace
import torch
import transformers
from transformers.models.modernbert.modeling_modernbert import ModernBertModel
from genatator_core.amt_models import AMTTokenClassifier,_stable_associate,_stable_update_mem
from kernels.selected.amt import AMTBody
from kernels.selected.core import Captured,copy_rows,method
from kernels.model.pointwise_lanes.api import Leaves
from kernels.model.amt_projection import CorrectedProjection

class DPFPScope:
    def __init__(self,owner):self.layers=tuple(owner.amt.memory_cell.get_layers());self.kernel=Leaves()
    @contextmanager
    def scope(self):
        with ExitStack() as stack:
            for layer in self.layers:
                native=layer.phi
                def phi(value,_native=native):
                    if value.dtype==torch.float32 and value.ndim==4 and value.shape[:2]==(1,1) and value.shape[-1]==64 and value.shape[-2] in (20,1024):return self.kernel.dpfp(value)
                    return _native(value)
                layer.phi=phi;stack.callback(setattr,layer,'phi',native)
            yield

class FullOutputBody(AMTBody):
    def __init__(self,owner,input_ids,attention_mask):
        self.keep=attention_mask[0].bool().nonzero().flatten();ids=input_ids[0].index_select(0,self.keep);self.compact_mask=torch.ones_like(ids)
        shim=SimpleNamespace(amt=owner.amt,segment_size=owner.amt.rmt_config['segment_size'])
        super().__init__(shim,ids,self.compact_mask,0,modern=True,a5=False,kernels=None)
        self.output_shape=(1,input_ids.shape[1],owner.hidden_size);self.terminal=False
        self.zero_buffers=tuple((torch.zeros((1,layer.n_heads,layer.d_key//layer.n_heads,layer.d_model//layer.n_heads),device=input_ids.device,dtype=torch.float32),torch.zeros((1,layer.n_heads,layer.d_key//layer.n_heads),device=input_ids.device,dtype=torch.float32)) for layer in self.layers)
    def __call__(self,input_ids):
        self.cursor=0;self.current_role=0;ids=input_ids[0].index_select(0,self.keep)
        with self.scope():compact=self.original(input_ids=ids.unsqueeze(0),attention_mask=self.compact_mask.unsqueeze(0)).logits
        output=compact.new_zeros(self.output_shape);output[0].index_copy_(0,self.keep,compact[0]);return {'hidden':output}

class EncoderGraph:
    def __init__(self,owner,inputs,kernels,projection):
        config=owner.amt.memory_cell.model.config;previous=config.reference_compile
        try:
            if projection is not None:config.reference_compile=False
            self.body=FullOutputBody(owner,inputs['input_ids'],inputs['attention_mask'])
            with kernels.scope(),ExitStack() as stack:
                if projection is not None:stack.enter_context(projection.scope(qualify=False,qualified_only=True))
                self.recorded=Captured(self.body,{'input_ids':inputs['input_ids']})
        finally:config.reference_compile=previous
    def predict(self,input_ids):
        self.recorded.static_args['input_ids'].copy_(input_ids);self.recorded.graph.replay();return self.recorded.outputs['hidden']
    def close(self):
        if getattr(self,'recorded',None) is not None:self.recorded.close();self.recorded=None
        self.body=None

def admitted(owner):
    if type(owner) is not AMTTokenClassifier or owner.training:return False
    if torch.__version__.split('+')[0]!='2.5.1' or torch.version.cuda!='12.1' or transformers.__version__!='4.55.4':return False
    cell=owner.amt.memory_cell;encoder=cell.model;layers=tuple(cell.get_layers());parameters=tuple(owner.parameters());settings=owner.amt.rmt_config
    if type(encoder) is not ModernBertModel or owner.hidden_size not in (768,1024):return False
    if len(layers)!=(22 if owner.hidden_size==768 else 28) or cell.num_mem_tokens!=20 or settings.get('segment_size')!=1004:return False
    if not parameters or parameters[0].device.type!='cuda' or torch.cuda.get_device_capability(parameters[0].device)!=(8,0):return False
    if any(p.dtype!=torch.float32 or p.device!=parameters[0].device for p in parameters):return False
    if encoder.config._attn_implementation!='sdpa' or cell.use_sink or cell.wrap_pos or cell.act_on or cell.attend_to_previous_input:return False
    if settings.get('sliding_window',False) or settings.get('act_on',False) or settings.get('attend_to_previous_input',False):return False
    if any(module.training or module._forward_hooks or module._forward_pre_hooks for module in owner.amt.modules()):return False
    return all(layer.associate.__func__ is _stable_associate and layer.update_mem.__func__ is _stable_update_mem and layer.use_denom and not layer.gating and layer.n_heads==1 and layer.d_key==384 and layer.d_model==owner.hidden_size and layer.layer.attn.head_dim==64 for layer in layers)

class AMTEncoderPlan:
    def __init__(self,owner,rows,*,mode='native',max_shapes=32):
        self.owner=owner;self.closed=False;self.frames={};self.projection=None;self.kernels=None;self.config=owner.amt.memory_cell.model.config;self.previous_policy=self.config.reference_compile
        self.metadata={'route':'native','mode':mode,'enabled':False,'all_roles_and_Wz_native':True,'terminal_writes_pruned':False,'rank_or_prefix_compaction':False}
        device=next(owner.parameters()).device
        for key,row in rows.items():
            value=row.get('input_ids')
            if not isinstance(value,torch.Tensor) or value.ndim!=2 or value.shape[0]!=1:raise ValueError('Prepared AMT encoder requires whole-model B1 [1,T] inputs')
        if not admitted(owner):self.metadata['fallback_reason']='outside_verified_ModernGENA_FP32_annotation_AMT';return
        if len(rows)>max_shapes:self.metadata['fallback_reason']='frozen_encoder_row_budget';return
        snapshots=copy_rows({key:{name:row[name] for name in ('input_ids','attention_mask')} for key,row in rows.items()},device);baseline=torch.cuda.memory_reserved(device)
        try:
            with torch.no_grad(),torch.autocast('cuda',enabled=False):
                self.kernels=DPFPScope(owner)
                expected={}
                for key,row in snapshots.items():expected[key]=owner.encode_hidden(**row['gpu']).detach().cpu().contiguous().clone()
                stock=self.config.reference_compile;self.metadata['stock_compile_policy']=stock
                if mode=='fp16x3':
                    self.projection=CorrectedProjection(owner);previous=self.config.reference_compile
                    try:
                        self.config.reference_compile=False
                        with self.kernels.scope(),self.projection.scope(qualify=True,qualified_only=True):
                            for row in snapshots.values():owner.encode_hidden(**row['gpu'])
                    finally:self.config.reference_compile=previous
                for key,row in snapshots.items():
                    if torch.cuda.mem_get_info(device)[0]<12*1024**3:raise MemoryError('AMT encoder reserve')
                    frame=EncoderGraph.__new__(EncoderGraph)
                    try:EncoderGraph.__init__(frame,owner,row['gpu'],self.kernels,self.projection)
                    except BaseException:frame.close();raise
                    self.frames[key]=frame
                    if torch.cuda.memory_reserved(device)-baseline>32*1024**3:raise MemoryError('AMT encoder graph budget')
                    actual=frame.predict(row['gpu']['input_ids']).detach().cpu().contiguous().clone();reference=expected[key]
                    finite=bool(torch.isfinite(actual).all());difference=actual.double()-reference.double();relative=float(difference.norm()/reference.double().norm().clamp_min(1e-30));raw=torch.equal(actual.reshape(-1).view(torch.uint8),reference.reshape(-1).view(torch.uint8))
                    if not finite or (not raw if mode=='native' else relative>.002):raise ValueError('AMT encoder prepared hidden admission failed')
                assert self.config.reference_compile==stock
                self.metadata.update(route='raw_full_output_AMT_graph' if mode=='native' else 'corrected_FP16x3_full_output_AMT_graph',enabled=True,graph_count=len(self.frames),mixed_record_compile_policy=False if mode=='fp16x3' else stock)
        except Exception as error:
            self.metadata['fallback_reason']=type(error).__name__+': '+str(error);self._release();self.config.reference_compile=self.previous_policy
    @contextmanager
    def scope(self,row_id):
        if self.closed:raise RuntimeError('Prepared AMT encoder is closed')
        frame=self.frames.get(row_id)
        if frame is None:yield;return
        def encoded(owner,input_ids=None,attention_mask=None):return frame.predict(input_ids)
        with method(self.owner,'encode_hidden',encoded):yield
    def _release(self):
        for frame in self.frames.values():frame.close()
        self.frames.clear()
        if self.projection is not None:self.projection.close();self.projection=None
        self.kernels=None
    def close(self):
        if self.closed:return
        self._release();self.config.reference_compile=self.previous_policy;self.closed=True
