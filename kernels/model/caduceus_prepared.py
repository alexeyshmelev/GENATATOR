"""Exact graph for a supplied finite untied PS model; no checkpoint loading."""
import torch
from genatator_core.sequence_models import CaduceusTranscriptTypeMiddleLossSequenceClassifier,_binary_sequence_loss,_sequence_labels,_special_token_positions
from kernels.selected.core import PreparedPlan,NativeEntry,copy_rows,Captured

def owned(x):return None if x is None else x.detach().cpu().contiguous().clone()
def raw(a,b):return a is None and b is None or a is not None and b is not None and bool(torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8)))
class Body:
    def __init__(self,model,position,device):self.model=model;self.position=torch.tensor([position],device=device);self.batch=torch.arange(1,device=device)
    def __call__(self,input_ids,labels=None):
        out=self.model.caduceus_model(input_ids=input_ids,output_hidden_states=True);hidden=out.last_hidden_state;middle=out.hidden_states[len(out.hidden_states)//2]
        logits=self.model.classifier(hidden[self.batch,self.position]);middle_logits=self.model.middle_classifier(middle[self.batch,self.position])
        loss=None if labels is None else .5*(_binary_sequence_loss(logits,labels)+_binary_sequence_loss(middle_logits,labels))
        return {'logits':logits,'loss':loss,'hidden':hidden,'middle':middle}
def prepare_finite_ps(model,profile,rows):
    device=next(model.parameters()).device;owned_rows=copy_rows(rows,device)
    def fallback(reason):return PreparedPlan({i:NativeEntry(model,row['gpu'],profile.configured_precision) for i,row in owned_rows.items()},metadata={'profile':profile.name,'route':'native','admitted_rows':0,'reason':reason,'checkpoint_loader_unchanged':True})
    compatible=(type(model) is CaduceusTranscriptTypeMiddleLossSequenceClassifier and not model.training and model.hidden_size==512 and device.type=='cuda'
                and torch.cuda.get_device_capability(device)==(8,0) and model.caduceus_model.config.rcps is True and model.caduceus_model.config.bidirectional_weight_tie is False)
    if not compatible:return fallback('outside_verified_finite_untied_PS_scope')
    mixers=[m for m in model.caduceus_model.modules() if hasattr(m,'mamba_fwd') and hasattr(m,'mamba_rev')]
    if len(mixers)!=16 or any(getattr(m.mamba_fwd,n).weight.data_ptr()==getattr(m.mamba_rev,n).weight.data_ptr() for m in mixers for n in ('in_proj','out_proj')):return fallback('untied_projection_storage_missing')
    if any(p.is_floating_point() and not bool(torch.isfinite(p).all()) for p in model.parameters()):return fallback('nonfinite_supplied_native_state')
    captures={};entries={};resources=[]
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            for row_id,row in owned_rows.items():
                cpu,gpu=row['cpu'],row['gpu']
                if cpu['input_ids'].shape!=(1,8193):
                    entries[row_id]=NativeEntry(model,gpu,profile.configured_precision);continue
                native=model(**gpu);again=model(**gpu)
                if not raw(owned(native.logits),owned(again.logits)) or not raw(owned(native.loss),owned(again.loss)) or not bool(torch.isfinite(native.logits).all()) or native.loss is not None and not bool(torch.isfinite(native.loss).all()):raise ValueError('native_finite_AA_admission_failed')
                position=int(_special_token_positions(cpu['input_ids'],int(model.sep_token_id.cpu()),attention_mask=cpu['attention_mask'],token_name='SEP').item())
                labels=_sequence_labels(gpu.get('transcript_type'),gpu.get('labels'));key=(position,None if labels is None else (tuple(labels.shape),tuple(labels.stride()),labels.dtype))
                args={'input_ids':gpu['input_ids'],'labels':labels}
                if key not in captures:captures[key]=Captured(Body(model,position,device),args);resources.append(captures[key])
                cap=captures[key]
                for k,v in args.items():
                    if isinstance(v,torch.Tensor):cap.static_args[k].copy_(v)
                cap.graph.replay();torch.cuda.synchronize()
                reference=model.caduceus_model(input_ids=gpu['input_ids'],output_hidden_states=True)
                if not raw(reference.last_hidden_state,cap.outputs['hidden']) or not raw(reference.hidden_states[len(reference.hidden_states)//2],cap.outputs['middle']) or not raw(native.logits,cap.outputs['logits']) or not raw(native.loss,cap.outputs['loss']):raise ValueError('final_middle_public_raw_admission_failed')
                entries[row_id]=cap.entry(args)
        return PreparedPlan(entries,resources,metadata={'profile':profile.name,'route':'finite_supplied_untied_PS_native_graph','admitted_rows':sum(not isinstance(e,NativeEntry) for e in entries.values()),'graph_count':len(captures),'checkpoint_loader_unchanged':True,'no_fixture_or_weight_construction':True})
    except Exception as error:
        for resource in reversed(resources):resource.close()
        return fallback(type(error).__name__+': '+str(error))
