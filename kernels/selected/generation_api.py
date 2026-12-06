"""Named opt-in B1 ModernGENA Gemma generation with the original model object."""
from contextlib import ExitStack
import functools
import weakref
import transformers
from types import SimpleNamespace
import torch
from transformers.modeling_outputs import TokenClassifierOutput
from genatator_core.gpt_head import T5GemmaSegmentationHead,GPT2SegmentationHead
from transformers.models.modernbert.modeling_modernbert import ModernBertModel
from kernels.selected.core import PreparedPlan,copy_rows,method
from kernels.model.gemma_generation import AnchoredGraph,ChronologicalGeneration
from kernels.model.gpt2_generation import PreparedGPT2Generation
from kernels.model.gpt2_short_generation import ShortGraph as GPT2ShortGraph

GEMMA_PROFILES=tuple('moderngena_'+size+'_'+suffix for size in ('base','large') for suffix in ('gpt','rmt_gpt','amt_gpt'))
GPT2_PROFILES=tuple(name+'2' for name in GEMMA_PROFILES)
DECODER_PROFILES=GEMMA_PROFILES+GPT2_PROFILES
_GPT2_SHORT_PROFILES=frozenset(('moderngena_base_gpt2','moderngena_base_amt_gpt2'))
_GPT2_SHIFTED_PROFILES=frozenset(('moderngena_base_gpt2',))
_FAST_PROFILES=frozenset((*GEMMA_PROFILES,*_GPT2_SHORT_PROFILES,*_GPT2_SHIFTED_PROFILES))
# Encoder activation is per-profile after actual named lifecycle admission.
_ENCODER_PROFILES=frozenset(('moderngena_base_gpt','moderngena_large_gpt','moderngena_base_rmt_gpt','moderngena_large_rmt_gpt','moderngena_base_gpt2','moderngena_base_amt_gpt','moderngena_base_amt_gpt2'))
_CANDIDATE_ENCODER_PROFILES={
    'moderngena_base_gpt':'plain','moderngena_large_gpt':'plain',
    'moderngena_base_rmt_gpt':'rmt','moderngena_large_rmt_gpt':'rmt',
    'moderngena_base_gpt2':'plain',
    'moderngena_base_amt_gpt':'amt','moderngena_base_amt_gpt2':'amt',
}
_FACTORIES=weakref.WeakKeyDictionary()

class ConfigLifetime:
    def __init__(self,model):
        self.values=[];seen=set()
        for module in model.modules():
            config=getattr(module,'config',None)
            if config is not None and id(config) not in seen and hasattr(config,'reference_compile'):
                seen.add(id(config));self.values.append((config,config.reference_compile))
    def close(self):
        for config,value in self.values:config.reference_compile=value

class GenerationEntry:
    def __init__(self,model,inputs,decoder=None,encoder_plan=None,row_id=None):
        self.model=model;self.inputs=inputs;self.decoder=decoder;self.encoder_plan=encoder_plan;self.row_id=row_id
    def predict_cpu(self):
        with torch.no_grad(),torch.autocast('cuda',enabled=False),ExitStack() as stack:
            if self.encoder_plan is not None:stack.enter_context(self.encoder_plan.scope(self.row_id))
            if self.decoder is None:output=self.model.generate(**self.inputs)
            else:
                def generate(owner,projected):return self.decoder.predict(projected)
                with method(self.model.gpt_head,'_generate_single',generate):output=self.model.generate(**self.inputs)
            return TokenClassifierOutput(logits=output.detach().cpu().contiguous().clone())

def admitted(model,profile):
    if torch.__version__.split('+')[0]!='2.5.1' or torch.version.cuda!='12.1' or transformers.__version__!='4.55.4':return False
    head=getattr(model,'gpt_head',None)
    if type(head) not in (T5GemmaSegmentationHead,GPT2SegmentationHead) or model.training:return False
    if not any(isinstance(module,ModernBertModel) for module in model.modules()):return False
    expected='AMTGPTSegmentationModel' if '_amt_' in profile else 'RMTGPTSegmentationModel' if '_rmt_' in profile else 'GenaModernGPTSegmentationModel'
    if type(model).__name__!=expected or model.hidden_size!=(768 if '_base_' in profile else 1024):return False
    parameters=tuple(head.parameters())
    if not parameters or parameters[0].device.type!='cuda' or torch.cuda.get_device_capability(parameters[0].device)!=(8,0):return False
    if torch.backends.cuda.matmul.allow_tf32 or any(p.dtype!=torch.float32 or p.device!=parameters[0].device for p in parameters):return False
    if head.decoder_hidden_size!=256 or head.num_decoder_layers not in (2,4) or head.context_size!=8192 or head.cross_attention_span!=16384:return False
    if head.decoder.config._attn_implementation!='sdpa':return False
    for module in head.modules():
        if module.training or module._forward_hooks or module._forward_pre_hooks:return False
    if type(head) is GPT2SegmentationHead:
        return head.num_decoder_layers==2 and all(block.attn.head_dim==64 and block.attn.num_heads==4 and block.attn.scale_attn_weights and not block.attn.scale_attn_by_inverse_layer_idx and not block.attn.reorder_and_upcast_attn for block in head.decoder.h)
    return all(layer.self_attn.head_dim==64 and layer.self_attn.num_key_value_groups==1 and layer.self_attn.q_proj.out_features==256 and layer.self_attn.sliding_window==8192 for layer in head.decoder.layers)

class DecoderCache:
    """Own qualified decoder graphs for one fixed model and CUDA stream."""

    def __init__(self, model, profile, max_shapes=255):
        self.profile = profile
        self.device = next(model.parameters()).device
        self.head = getattr(model, "gpt_head", None)
        self.eligible = profile in _FAST_PROFILES and admitted(model, profile)
        self.native_generate = self.head._generate_single if self.eligible else None
        self.max_shapes = max_shapes
        self.baseline = torch.cuda.memory_reserved(self.device) if self.eligible else 0
        self.graphs = {}
        self.long_decoder = None
        self.budget_full = False

    def select(self, projected):
        if not self.eligible or (
            projected.ndim != 3 or projected.shape[0] != 1
            or projected.shape[-1] != 256 or projected.dtype != torch.float32
            or projected.device != self.device
        ):
            return None
        head = self.head
        length = projected.shape[1]
        is_gpt2 = type(head) is GPT2SegmentationHead
        if length > head.context_size:
            if is_gpt2 and self.profile not in _GPT2_SHIFTED_PROFILES:
                return None
            if self.long_decoder is None:
                if is_gpt2:
                    self.long_decoder = PreparedGPT2Generation(head, projected, original=self.native_generate)
                else:
                    self.long_decoder = ChronologicalGeneration(head, original=self.native_generate)
            return self.long_decoder
        if length < 5 or (is_gpt2 and self.profile not in _GPT2_SHORT_PROFILES):
            return None
        if length in self.graphs:
            return self.graphs[length]
        if self.budget_full or len(self.graphs) >= self.max_shapes or torch.cuda.mem_get_info(self.device)[0] < 12 * 1024**3:
            return None
        graph_type = GPT2ShortGraph if is_gpt2 else AnchoredGraph
        graph = graph_type.__new__(graph_type)
        try:
            graph_type.__init__(graph, head, projected)
        except BaseException:
            graph.close()
            raise
        if torch.cuda.memory_reserved(self.device) - self.baseline > 32 * 1024**3:
            graph.close()
            self.budget_full = True
            return None
        self.graphs[length] = graph
        return graph

    def close(self):
        for graph in reversed(tuple(self.graphs.values())):
            graph.close()
        self.graphs.clear()
        self.long_decoder = None


def prepare_generation(model,rows,*,profile=None,max_shapes=255):
    profile=profile or _FACTORIES[model]
    if profile not in DECODER_PROFILES:raise ValueError('Unknown Gemma generation profile: '+profile)
    device=next(model.parameters()).device;owned=copy_rows(rows,device);entries={};decoder_cache=DecoderCache(model,profile,max_shapes);resources=[ConfigLifetime(model),decoder_cache];native=0;long_count=0;eligible=decoder_cache.eligible
    try:
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            for row_id,row in owned.items():
                inputs=row['gpu'];decoder=None
                ids=inputs.get('input_ids')
                if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:raise ValueError('Prepared generation requires input_ids shaped [1,T]')
                if eligible:
                    captured={}
                    def observe(owner,projected):
                        captured['projected']=projected.detach()
                        return projected.new_zeros((1,projected.shape[1],2))
                    with method(model.gpt_head,'_generate_single',observe):model.generate(**inputs)
                    projected=captured['projected']
                    decoder=decoder_cache.select(projected)
                    if decoder is not None and decoder is decoder_cache.long_decoder:long_count+=1
                if decoder is None:native+=1
                entries[row_id]=GenerationEntry(model,inputs,decoder)
            encoder_metadata={'enabled':False,'reason':('outside_verified_generation_configuration' if profile in _ENCODER_PROFILES and not eligible else 'named_encoder_lifecycle_pending' if profile in _CANDIDATE_ENCODER_PROFILES else 'not_a_candidate_encoder_profile')}
            has_active_decoder=any(entry.decoder is not None for entry in entries.values())
            if type(model.gpt_head) is GPT2SegmentationHead and not has_active_decoder:
                encoder_metadata={'enabled':False,'reason':'no_qualified_decoder_entries'}
            if eligible and profile in _ENCODER_PROFILES and profile in _CANDIDATE_ENCODER_PROFILES and (type(model.gpt_head) is not GPT2SegmentationHead or has_active_decoder):
                encoder_plan=None
                try:
                    kind=_CANDIDATE_ENCODER_PROFILES[profile]
                    if kind=='amt':
                        from kernels.model.amt_annotation_prepared import AMTEncoderPlan
                        encoder_plan=AMTEncoderPlan(model.amt_encoder,rows,mode='native')
                    else:
                        from kernels.model.generation_encoder_prepared import GenerationEncoderPlan
                        encoder_plan=GenerationEncoderPlan(model,rows,recurrent=kind=='rmt')
                    resources.append(encoder_plan)
                    encoder_metadata=dict(encoder_plan.metadata)
                    for row_id,entry in entries.items():
                        if type(model.gpt_head) is GPT2SegmentationHead and entry.decoder is None:continue
                        entry.encoder_plan=encoder_plan;entry.row_id=row_id
                except Exception as error:
                    if encoder_plan is not None:encoder_plan.close()
                    encoder_metadata={'enabled':False,'fallback_reason':type(error).__name__+': '+str(error)}
    except BaseException:
        for resource in reversed(resources):resource.close()
        raise
    attached_rows=[row_id for row_id,entry in entries.items() if entry.encoder_plan is not None] if encoder_metadata.get('enabled',True) else []
    encoder_metadata['attached_rows']=attached_rows
    recipe_prefix='Prepared encoder graph and native five-track assembly; ' if attached_rows else 'Native encoder/five-track assembly; '
    gpt2_recipe=('FP32 active-mask short graph' if profile in _GPT2_SHORT_PROFILES else 'native short decoder')+' and '+('terminal-query shifted decoder' if profile in _GPT2_SHIFTED_PROFILES else 'native over-context generation')+'; tiny/unsupported native'
    return PreparedPlan(entries,resources,metadata={'profile':profile,'task':'segmentation_generation','batch_size':1,'precision':'native standalone FP32','recipe':((recipe_prefix+(gpt2_recipe if type(model.gpt_head) is GPT2SegmentationHead else 'split-Q1 anchored graph and FP32 Q1 chronological long loop')) if eligible else 'Native generation passthrough'),'graph_count':len(decoder_cache.graphs),'native_chronological_entries':long_count,'native_fallback_entries':native,'validation_in_replay':False,'original_model_object':True,'encoder':encoder_metadata,'fast_profile_verified':profile in _FAST_PROFILES,'fast_short_profile_verified':profile in GEMMA_PROFILES or profile in _GPT2_SHORT_PROFILES,'fast_shifted_profile_verified':profile in GEMMA_PROFILES or profile in _GPT2_SHIFTED_PROFILES,'native_fallback_reason':None if eligible else 'Profile pending numerical qualification or unsupported preparation geometry'})

class GenerationProfile:
    def __init__(self,name):self.name=name
    def __call__(self,factory):
        @functools.wraps(factory)
        def create(*args,**kwargs):
            model=factory(*args,**kwargs);_FACTORIES[model]=self.name;return model
        return create
    def prepare(self,model,rows):return prepare_generation(model,rows,profile=self.name)

for _name in DECODER_PROFILES:globals()[_name]=GenerationProfile(_name)
__all__=['prepare_generation','GEMMA_PROFILES','GPT2_PROFILES','DECODER_PROFILES']+list(DECODER_PROFILES)
