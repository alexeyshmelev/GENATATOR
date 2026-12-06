"""Four classifier classes, fourteen explicit transcript-type profile rows."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Profile:
    name:str
    family:str
    backbone:str
    size:str
    classifier:str
    configured_precision:str
    backend:str|None=None
    input_width:int=1024

PLAIN='genatator_core.sequence_models.GenaModernTranscriptTypeClassifier'
RMT='genatator_core.sequence_models.RMTTranscriptTypeClassifier'
AMT='genatator_core.sequence_models.AMTTranscriptTypeClassifier'
CADUCEUS='genatator_core.sequence_models.CaduceusTranscriptTypeMiddleLossSequenceClassifier'

PROFILES={}
for backbone in ('gena','moderngena'):
    for size in ('base','large'):
        for family,cls in (('plain',PLAIN),('rmt',RMT),('amt',AMT)):
            name=f'{backbone}_{size}_'+('plain' if family=='plain' else family+'_plain')
            if backbone=='moderngena':
                if family=='amt':backend='amt_base' if size=='base' else 'modern_stock_amt'
                elif family=='plain':backend='direct_base' if size=='base' else 'modern_stock'
                else:backend='modern_stock'
            else:backend='legacy_gena_head' if family=='plain' and size=='base' else 'legacy_gena'
            PROFILES[name]=Profile(name,family,backbone,size,cls,'FP32' if backbone=='moderngena' and family=='amt' else 'BF16 autocast',backend,512 if backbone=='gena' and family=='plain' else 1024)
for variant in ('ph','ps'):
    name=f'caduceus_{variant}_middle_loss'
    PROFILES[name]=Profile(name,'caduceus','caduceus',variant,CADUCEUS,'BF16 autocast','caduceus',8193)
assert len(PROFILES)==14

def get_profile(name):
    if name not in PROFILES:raise ValueError(f'Unknown transcript-type profile {name!r}; choose one of {tuple(PROFILES)}')
    return PROFILES[name]
