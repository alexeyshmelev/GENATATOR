"""Selected opt-in corrected Large AMT preparation. Prediction is fixed replay."""
from types import SimpleNamespace
import torch
from genatator_core.sequence_models import AMTTranscriptTypeClassifier
from .core import PreparedPlan,NativeEntry,copy_rows,capture
from .amt import AMTKernels,ConfigLifetime,prepare_amt
from .amt_mixed_large_body import LargeMixedAMTBody,CorrectedPrefixProjection
from kernels.model.pointwise_lanes.api import Leaves
from kernels.model.amt_rope16 import Rope16

def admitted(model,profile):
    encoder=model.amt.memory_cell.model;cell=model.amt.memory_cell;layers=tuple(cell.get_layers());rmt=model.amt.rmt_config
    parameters=tuple(model.parameters())
    if not parameters or parameters[0].device.type!='cuda':return False
    return (profile.size=='large' and profile.configured_precision=='FP32' and not model.training
      and model.segment_size==1004 and rmt.get('segment_size')==1004 and getattr(model,'segment_alignment','left')=='left'
      and rmt.get('segment_alignment','left')=='left' and not rmt.get('sliding_window',False)
      and not rmt.get('attend_to_previous_input',False) and not rmt.get('act_on',False)
      and cell.num_mem_tokens==20 and not cell.use_sink and not cell.wrap_pos and not cell.act_on
      and not cell.attend_to_previous_input and cell.previous_input is None
      and not getattr(encoder.config,'use_cache',False) and not torch.backends.cuda.matmul.allow_tf32 and torch.cuda.get_device_capability(parameters[0].device)==(8,0)
      and encoder.config.hidden_size==1024 and encoder.config._attn_implementation=='sdpa' and len(layers)==28
      and all(type(layer).__name__=='AssociativeLayerWrapper' and layer.n_heads==1 and not layer.gating
        and layer.use_denom and layer.num_mem_tokens==20 and layer.d_key==384 and layer.d_model==1024
        and not layer.generate_mode and not layer.training and not layer.layer.training
        and layer.layer.attn.num_heads==16 and layer.layer.attn.head_dim==64
        and layer.layer.attn.local_attention==((-1,-1) if index%3==0 else (64,64))
        and layer.layer.mlp.Wi.weight.shape==(5248,1024) and layer.layer.mlp.Wo.weight.shape==(1024,2624)
        for index,layer in enumerate(layers))
      and all(parameter.device==parameters[0].device and parameter.dtype==torch.float32 for parameter in parameters))

def prepare_large_mixed_amt(model,profile,rows,*,max_shapes=255):
    if not admitted(model,profile):return prepare_amt(model,profile,rows,max_shapes=max_shapes)
    device=next(model.parameters()).device;owned=copy_rows(rows,device);entries={};resources=[];captures={};fallback={};native_count=0;budget_full=False
    encoder=model.amt.memory_cell.model;previous=encoder.config.reference_compile;encoder.config.reference_compile=False;resources.append(ConfigLifetime(encoder.config,previous))
    proxy=SimpleNamespace(cls_token=model.cls_token.detach().cpu().clone(),sep_token=model.sep_token.detach().cpu().clone(),pad_token_id=model.pad_token_id,segment_size=model.segment_size)
    try:
        projection=CorrectedPrefixProjection(model);resources.append(projection);kernels=Leaves();resources.append(kernels);rope_kernel=Rope16();resources.append(rope_kernel);baseline=torch.cuda.memory_reserved(device)
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            for row_id,row in owned.items():
                cpu=row['cpu'];gpu=row['gpu'];ids,mask=AMTTranscriptTypeClassifier._prepare_sample(proxy,cpu['input_ids'][0],cpu['attention_mask'][0]);position=int((ids==int(proxy.cls_token.item())).nonzero()[0]);full=ids.numel()==2008 and bool(cpu['attention_mask'].all())
                if ids.numel()==2008 and not full:fallback[row_id]=cpu;continue
                if ids.numel()>2008:fallback[row_id]=cpu;continue
                labels=gpu.get('transcript_type') if gpu.get('transcript_type') is not None else gpu.get('labels');label_key=None if labels is None else (tuple(labels.shape),tuple(labels.stride()),labels.dtype)
                key=(ids.numel(),mask.numpy().tobytes(),position,label_key,full);args={'input_ids':ids.to(device),'attention_mask':mask.to(device),'labels':labels}
                if key not in captures:
                    if budget_full or len(captures)>=max_shapes or torch.cuda.mem_get_info(device)[0]<12*1024**3:
                        entries[row_id]=NativeEntry(model,gpu,profile.configured_precision);native_count+=1;continue
                    body=LargeMixedAMTBody(model,args['input_ids'],args['attention_mask'],position,a5=False,kernels=kernels,modern=True,full=full,projection=projection,dpfp=kernels.dpfp if full else None,rope_kernel=rope_kernel if full else None)
                    compatible=(len(body.padded)==2 and all(value.shape==(1,1024) for value in body.padded) and torch.equal(body.padded[0][0].nonzero().flatten(),body.keep)) if full else len(body.padded)==1 and body.padded[0].shape[1]<=1024
                    if not compatible:fallback[row_id]=cpu;continue
                    body.qualifying=True;body(**args);torch.cuda.synchronize();body.qualifying=False;recorded=capture(body,args)
                    if torch.cuda.memory_reserved(device)-baseline>32*1024**3:
                        recorded.close();budget_full=True;entries[row_id]=NativeEntry(model,gpu,profile.configured_precision);native_count+=1;continue
                    captures[key]=recorded;resources.append(recorded)
                entries[row_id]=captures[key].entry(args)
            if fallback:
                exact=prepare_amt(model,profile,fallback,max_shapes=max(0,max_shapes-len(captures)));resources.append(exact);entries.update(exact._entries)
    except BaseException:
        for resource in reversed(resources):
            if hasattr(resource,'close'):resource.close()
        raise
    return PreparedPlan(entries,resources,metadata={'profile':profile.name,'recipe':'Corrected cuBLAS FP16x3 both roles/single, compact prefix, FP32 rank20/DPFP/module-local halo/exact H16 RoPE; exact alternate/unsupported path','mixed_precision':True,'graph_count':len(captures),'native_entries':native_count,'exact_alternate_entries':len(fallback),'validation_in_prediction':False,'quality_receipt':'kernels/benchmark/amt_tensorcore/large_final_963/result.json'})
