"""Preparation-only admission for unused final writes in native GENA Base AMT."""
import hashlib
import inspect
from pathlib import Path
import torch
import transformers
from genatator_core.sequence_models import AMTTranscriptTypeClassifier

WRAPPER_SHA256='17435722b72a846130cb6c7a1d39f6223857fb4434598a70cc4b57b46f19efa7'
ENCODER_SHA256='300f66dedc55c0a17d1975ef2bbc27aabcb09569599768c6ae8f1b766e2093b9'

def source_matches(owner,expected):
    path=inspect.getsourcefile(owner)
    return path is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected

def admitted(model,profile):
    if profile.name!='gena_base_amt_plain' or profile.configured_precision!='BF16 autocast':return False
    if torch.__version__.split('+')[0]!='2.5.1' or torch.version.cuda!='12.1' or transformers.__version__!='4.55.4':return False
    if type(model) is not AMTTranscriptTypeClassifier or model.training:return False
    try:
        wrapper=model.amt;cell=wrapper.memory_cell;encoder=cell.model;config=encoder.config;layers=tuple(cell.get_layers());parameters=tuple(model.parameters());settings=wrapper.rmt_config
        if not parameters or parameters[0].device.type!='cuda' or torch.cuda.get_device_capability(parameters[0].device)!=(8,0):return False
        if any(parameter.dtype!=torch.float32 or parameter.device!=parameters[0].device for parameter in parameters):return False
        if model.segment_size!=502 or settings.get('segment_size')!=502 or cell.num_mem_tokens!=10 or len(layers)!=12:return False
        if config.model_type!='bert' or config.hidden_size!=768 or config.max_position_embeddings!=512 or config.position_embedding_type!='absolute' or config._attn_implementation!='eager':return False
        if cell.use_sink or cell.wrap_pos or cell.act_on or cell.attend_to_previous_input or cell.previous_input is not None:return False
        if settings.get('sliding_window',False) or settings.get('attend_to_previous_input',False) or settings.get('act_on',False) or settings.get('segment_alignment','left')!='left':return False
        if wrapper.training or wrapper.last_state is not None or wrapper.forward.__func__ is not type(wrapper).forward:return False
        if not source_matches(type(wrapper),WRAPPER_SHA256) or not source_matches(type(encoder),ENCODER_SHA256):return False
        return all(type(layer).__name__=='AssociativeLayerWrapper' and not layer.training and not layer.layer.training and not layer.generate_mode and not layer.gating and layer.use_denom and layer.correction and layer.n_heads==1 and layer.num_mem_tokens==10 and layer.d_key==384 and layer.d_model==768 and not getattr(type(layer),'_genatator_fp32_associative_memory',False) for layer in layers)
    except (AttributeError,TypeError,OSError):return False
