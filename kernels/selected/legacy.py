"""One fixed prepared/native recipe for the eight GENA/Caduceus profiles."""
from types import SimpleNamespace,MethodType
import torch
from genatator_core.sequence_models import RMTTranscriptTypeClassifier,_binary_sequence_loss
from .core import PreparedPlan,NativeEntry,copy_rows,capture

class PlainBody:
    def __init__(self,model,position,device):
        self.model=model;self.position=torch.tensor([position],device=device);self.batch=torch.arange(1,device=device)
    def __call__(self,input_ids,attention_mask,token_type_ids=None,labels=None):
        hidden=self.model.hidden_backbone(input_ids=input_ids,attention_mask=attention_mask,token_type_ids=token_type_ids).logits
        logits=self.model.classifier(hidden[self.batch,self.position])
        return {'logits':logits,'loss':_binary_sequence_loss(logits,labels)}

class RMTBody:
    def __init__(self,model,nroles,device):
        self.model=model;self.nroles=nroles;self.embedding=model.model.get_input_embeddings();self.active=torch.tensor([0],device=device);self.position=torch.zeros(1,device=device,dtype=torch.long);self.batch=torch.arange(1,device=device)
    def __call__(self,labels=None,**values):
        model=self.model;memory=self.embedding(model.mem_token_ids).unsqueeze(0).expand(1,-1,-1)
        for index in range(self.nroles):
            ids=values['ids_'+str(index)];mask=ids.ne(model.pad_token_id).long();embedded=self.embedding(ids)
            active_memory=memory.index_select(0,self.active)
            embedded=torch.cat((embedded[:,:1],active_memory,embedded[:,1+model.num_mem_tokens:]),dim=1)
            hidden=model.model(input_ids=None,inputs_embeds=embedded,attention_mask=mask,token_type_ids=torch.zeros_like(ids),output_hidden_states=True,return_dict=True).logits
            memory=memory.index_copy(0,self.active,hidden[:,1:1+model.num_mem_tokens])
        logits=model.classifier(hidden[self.batch,self.position])
        return {'logits':logits,'loss':_binary_sequence_loss(logits,labels)}

def prepare_legacy(model,profile,rows,*,max_shapes=255):
    if profile.family=='caduceus' and profile.size=='ps':
        from kernels.model.caduceus_prepared import prepare_finite_ps
        return prepare_finite_ps(model,profile,rows)
    if profile.family=='amt':
        from .amt import prepare_amt
        return prepare_amt(model,profile,rows,max_shapes=max_shapes)
    device=next(model.parameters()).device;owned=copy_rows(rows,device)
    if profile.family=='caduceus' or (profile.family=='plain' and profile.size=='large'):
        return PreparedPlan({index:NativeEntry(model,row['gpu'],profile.configured_precision) for index,row in owned.items()},metadata={'profile':profile.name,'recipe':'previously selected native winner','validation_in_prediction':False})
    entries={};resources=[];captures={};baseline=torch.cuda.memory_reserved(device)
    proxy=None
    if profile.family=='rmt':
        proxy=SimpleNamespace(**{name:getattr(model,name) for name in ('pad_token_id','content_segment_size','max_n_segments','segment_size')})
        proxy.cls_token=model.cls_token.detach().cpu().clone();proxy.sep_token=model.sep_token.detach().cpu().clone();proxy.mem_token_ids=model.mem_token_ids.detach().cpu().clone()
        proxy._content_sequences=MethodType(RMTTranscriptTypeClassifier._content_sequences,proxy);proxy._make_segment=MethodType(RMTTranscriptTypeClassifier._make_segment,proxy)
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            for index,row in owned.items():
                cpu=row['cpu'];gpu=row['gpu'];labels=gpu.get('transcript_type') if gpu.get('transcript_type') is not None else gpu.get('labels')
                if profile.family=='plain':
                    token=int(model.cls_token_id.detach().cpu().item());position=int(((cpu['input_ids'][0]==token)&cpu['attention_mask'][0].bool()).long().argmax())
                    token_types=gpu.get('token_type_ids');token_key=None if token_types is None else (tuple(token_types.shape),tuple(token_types.stride()),token_types.dtype)
                    label_key=None if labels is None else (tuple(labels.shape),tuple(labels.stride()),labels.dtype)
                    args={'input_ids':gpu['input_ids'],'attention_mask':gpu['attention_mask'],'token_type_ids':token_types,'labels':labels};key=('plain',tuple(gpu['input_ids'].shape),position,label_key,token_key)
                    body=lambda:PlainBody(model,position,device)
                else:
                    segments=RMTTranscriptTypeClassifier._segments(proxy,cpu['input_ids'],cpu.get('attention_mask'));args={'ids_'+str(i):segment[0].to(device).unsqueeze(0) for i,segment in enumerate(segments)};args['labels']=labels;key=('rmt',len(segments),labels is None);body=lambda:RMTBody(model,len(segments),device)
                if key not in captures:
                    if len(captures)>=max_shapes:raise MemoryError('Prepared GENA shape budget exhausted')
                    if torch.cuda.mem_get_info(device)[0]<12*1024**3:raise MemoryError('Prepared GENA reserve exhausted')
                    recorded=capture(body(),args);captures[key]=recorded;resources.append(recorded)
                    if torch.cuda.memory_reserved(device)-baseline>32*1024**3:raise MemoryError('Prepared GENA graph budget exhausted')
                entries[index]=captures[key].entry(args)
    except BaseException:
        for resource in reversed(resources):resource.close()
        raise
    return PreparedPlan(entries,resources,metadata={'profile':profile.name,'recipe':'native GENA encoder and head graph with CPU-planned original framing','graph_count':len(captures),'validation_in_prediction':False})
