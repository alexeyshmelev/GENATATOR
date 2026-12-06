"""Selected prepared AMT classifier graphs. All audits live in benchmarks.

Prediction is the common fixed-copy/replay/owned-output entry, with no model or
input inspection. The caller freezes the model and prepared rows until close.
"""
from kernels.model.aot import aot_library
from contextlib import contextmanager, ExitStack
import ctypes
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from genatator_core.sequence_models import AMTTranscriptTypeClassifier, _binary_sequence_loss
from .core import PreparedPlan, NativeEntry, copy_rows, capture, method

class ConfigLifetime:
    def __init__(self,config,previous):self.config=config;self.previous=previous
    def close(self):self.config.reference_compile=self.previous

class AMTKernels:
    def __init__(self):
        self.pointwise=ctypes.CDLL(str(aot_library("pointwise_lanes/pointwise.cu", "libpointwise.so")))
        self.pointwise.dpfp_fp32.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_size_t]
        self.pointwise.dpfp_fp32.restype=ctypes.c_int
        self.rotary=ctypes.CDLL(str(aot_library("amt_projection/rope12.cu", "librope.so")))
        self.rotary.rope_launch.argtypes=[ctypes.c_void_p]*6+[ctypes.c_size_t]
        self.rotary.rope_launch.restype=ctypes.c_int
    def dpfp(self,value):
        output=torch.empty((1,1,value.shape[-2],384),device=value.device,dtype=value.dtype)
        status=self.pointwise.dpfp_fp32(value.data_ptr(),output.data_ptr(),value.shape[-2],torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('DPFP recording launch failed: '+str(status))
        return output
    def rope(self,q,k,table):
        out_q=torch.empty_strided((1,12,1024,64),(786432,64,768,1),device=q.device,dtype=q.dtype)
        out_k=torch.empty_strided((1,12,1024,64),(786432,64,768,1),device=k.device,dtype=k.dtype)
        status=self.rotary.rope_launch(q.data_ptr(),k.data_ptr(),table[0].data_ptr(),table[1].data_ptr(),out_q.data_ptr(),out_k.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('RoPE recording launch failed: '+str(status))
        return out_q,out_k

class AMTBody:
    def __init__(self,model,ids,mask,cls_position,*,a5=False,kernels=None,modern=True):
        self.model=model;self.amt=model.amt;self.cell=self.amt.memory_cell;self.encoder=self.cell.model
        self.layers=tuple(self.cell.get_layers());self.original=self.amt.forward;self.kernels=kernels;self.a5=a5;self.modern=modern;self.terminal=modern
        self.padded=[];self.masks=[];self.positions=[];self.current_role=0;self.cursor=0
        self.original_pad=self.cell.pad_attention_mask
        self.original_encoder=self.encoder.forward
        self.original_masks=self.encoder._update_attention_mask if modern else None
        for part in mask.split(model.segment_size):
            padded=self.original_pad(part.unsqueeze(0),dtype=torch.float32)
            self.padded.append(padded)
            self.positions.append(torch.arange(padded.shape[1],device=ids.device).unsqueeze(0))
            if modern:self.masks.append(self.original_masks(padded,output_attentions=False))
        self.zero_buffers=tuple((torch.zeros((1,layer.n_heads,layer.d_key//layer.n_heads,layer.d_model//layer.n_heads),dtype=next(layer.parameters()).dtype),torch.zeros((1,layer.n_heads,layer.d_key//layer.n_heads),dtype=next(layer.parameters()).dtype)) for layer in self.layers)
        self.index=torch.tensor([cls_position],device=ids.device,dtype=torch.long);self.batch_index=torch.arange(1,device=ids.device)
        self.tables=[]
        if a5:
            prototype=torch.empty((1,1024,3,12,64),device=ids.device,dtype=torch.float32)
            for layer in self.layers:self.tables.append(layer.layer.attn.rotary_emb(prototype,self.positions[0]))
    @contextmanager
    def scope(self):
        with ExitStack() as stack:
            def pad(owner,attention_mask,dtype=float):
                self.current_role=self.cursor;self.cursor+=1
                return self.padded[self.current_role]
            stack.enter_context(method(self.cell,'pad_attention_mask',pad))
            if self.modern:
                def masks(owner,attention_mask,output_attentions=False):return self.masks[self.current_role]
                def encoder(owner,*args,**kwargs):
                    kwargs['position_ids']=self.positions[self.current_role]
                    return self.original_encoder(*args,**kwargs)
                stack.enter_context(method(self.encoder,'_update_attention_mask',masks));stack.enter_context(method(self.encoder,'forward',encoder))
            for index,layer in enumerate(self.layers):
                original_update=layer.update_mem;original_forward=layer.forward;no_update=layer.forward_no_update;buffers=self.zero_buffers[index]
                def zero(owner,_buffers=buffers):
                    owner.W_mem,owner.z=_buffers;owner.first_seg=True;owner.seg_num=0
                def update(owner,tokens,_original=original_update):
                    if owner.first_seg:
                        owner.W_mem=torch.zeros(owner.W_mem.shape,device=tokens.device,dtype=owner.W_mem.dtype)
                        if owner.use_denom:owner.z=torch.zeros(owner.z.shape,device=tokens.device,dtype=owner.z.dtype)
                    return _original(tokens)
                def forward(owner,*args,_original=original_forward,_no_update=no_update,**kwargs):
                    return _no_update(*args,**kwargs) if self.terminal and self.current_role==len(self.padded)-1 else _original(*args,**kwargs)
                stack.enter_context(method(layer,'zero_mem',zero));stack.enter_context(method(layer,'update_mem',update));stack.enter_context(method(layer,'forward',forward))
                if self.a5:
                    previous=layer.phi;layer.phi=self.kernels.dpfp
                    stack.callback(setattr,layer,'phi',previous)
                    owner=layer.layer.attn;table=self.tables[index]
                    def attention(owner,hidden_states,output_attentions=False,_table=table,**kwargs):
                        qkv=owner.Wqkv(hidden_states).view(1,-1,3,owner.num_heads,owner.head_dim)
                        q,k,v=qkv.transpose(3,1).unbind(dim=2);q,k=self.kernels.rope(q,k,_table)
                        mask=kwargs['sliding_window_mask'] if owner.local_attention!=(-1,-1) else kwargs['attention_mask']
                        out=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.).transpose(1,2).contiguous().view(1,-1,owner.all_head_size)
                        return (owner.out_drop(owner.Wo(out)),)
                    stack.enter_context(method(owner,'forward',attention))
            yield
    def __call__(self,input_ids,attention_mask,labels=None):
        self.cursor=0;self.current_role=0
        with self.scope():hidden=self.original(input_ids=input_ids.unsqueeze(0),attention_mask=attention_mask.unsqueeze(0)).logits
        pooled=hidden[self.batch_index,self.index];logits=self.model.classifier(pooled)
        return {'logits':logits,'loss':_binary_sequence_loss(logits,labels)}

def prepare_amt(model,profile,rows,*,max_shapes=255):
    device=next(model.parameters()).device;owned=copy_rows(rows,device);entries={};resources=[];captures={};kernels=None;baseline=torch.cuda.memory_reserved(device);native_count=0;budget_full=False
    proxy=SimpleNamespace(cls_token=model.cls_token.detach().cpu().clone(),sep_token=model.sep_token.detach().cpu().clone(),pad_token_id=model.pad_token_id,segment_size=model.segment_size)
    encoder=model.amt.memory_cell.model;modern=profile.backbone=='moderngena';previous=getattr(encoder.config,'reference_compile',None)
    if modern:encoder.config.reference_compile=False;resources.append(ConfigLifetime(encoder.config,previous))
    from kernels.model.gena_amt_terminal import admitted as gena_terminal_admitted
    gena_terminal=gena_terminal_admitted(model,profile) and all(row['cpu']['input_ids'].ndim==2 and row['cpu']['input_ids'].shape[0]==1 for row in owned.values())
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=profile.configured_precision!='FP32',cache_enabled=False):
            for row_id,row in owned.items():
                cpu=row['cpu'];gpu=row['gpu'];ids,mask=AMTTranscriptTypeClassifier._prepare_sample(proxy,cpu['input_ids'][0],cpu['attention_mask'][0])
                position=int((ids==int(proxy.cls_token.item())).nonzero()[0]);a5=modern and profile.size=='base' and ids.numel()==2008 and bool(cpu['attention_mask'].all())
                labels=gpu.get('transcript_type') if gpu.get('transcript_type') is not None else gpu.get('labels')
                label_key=None if labels is None else (tuple(labels.shape),tuple(labels.stride()),labels.dtype)
                key=(ids.numel(),mask.numpy().tobytes(),position,label_key,a5)
                args={'input_ids':ids.to(device),'attention_mask':mask.to(device),'labels':labels}
                if key not in captures:
                    if budget_full or len(captures)>=max_shapes or torch.cuda.mem_get_info(device)[0]<12*1024**3:
                        entries[row_id]=NativeEntry(model,gpu,profile.configured_precision);native_count+=1;continue
                    if a5 and kernels is None:kernels=AMTKernels();resources.append(kernels)
                    body=AMTBody(model,args['input_ids'],args['attention_mask'],position,a5=a5,kernels=kernels,modern=modern)
                    if gena_terminal:body.terminal=True
                    recorded=capture(body,args)
                    if torch.cuda.memory_reserved(device)-baseline>32*1024**3:
                        recorded.close();budget_full=True;entries[row_id]=NativeEntry(model,gpu,profile.configured_precision);native_count+=1;continue
                    captures[key]=recorded;resources.append(recorded)
                entries[row_id]=captures[key].entry(args)
    except BaseException:
        for resource in reversed(resources):
            if hasattr(resource,'close'):resource.close()
        raise
    return PreparedPlan(entries,resources,metadata={'profile':profile.name,'recipe':('Native GENA Base AMT encoder/head graph with unused final writes omitted under admitted eval/no-carried-state contract' if gena_terminal else 'A5+DPFP terminal/head graph for eligible Modern Base full, native graph otherwise'),'terminal_writes_pruned':modern or gena_terminal,'gena_base_terminal_admitted':gena_terminal,'graph_count':len(captures),'native_entries':native_count,'validation_in_prediction':False})
