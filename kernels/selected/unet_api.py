"""Named opt-in nucleotide U-Net inference; separate from transcript profiles."""
import functools
# Full-output encoder profiles are activated only after named admission/lifecycle.
_AMT_FULL_ENCODER_PROFILES=frozenset(('moderngena_base_amt_unet','moderngena_large_amt_unet'))
_CANDIDATE_AMT_FULL_ENCODER_PROFILES=frozenset(('moderngena_base_amt_unet','moderngena_large_amt_unet'))
class UNetProfile:
    def __init__(self,name,hidden_size,family='plain'):self.name=name;self.hidden_size=hidden_size;self.family=family
    def __call__(self,factory):
        @functools.wraps(factory)
        def create(*args,**kwargs):
            return factory(*args,**kwargs)
        return create
    def prepare(self,model,rows):
        if self.family=='gena':
            from kernels.model.unet_gena_prepared import prepare_gena_unet
            return prepare_gena_unet(model,rows,profile=self.name,hidden_size=self.hidden_size)
        if self.family=='amt':
            if self.name in _AMT_FULL_ENCODER_PROFILES:
                from kernels.model.unet_amt_full_prepared import prepare_amt_unet_full
                return prepare_amt_unet_full(model,rows,profile=self.name,hidden_size=self.hidden_size)
            from kernels.model.unet_amt_prepared import prepare_amt_unet
            return prepare_amt_unet(model,rows,profile=self.name,hidden_size=self.hidden_size)
        if self.family=='rmt':
            from kernels.model.unet_rmt_prepared import prepare_rmt_unet
            return prepare_rmt_unet(model,rows,profile=self.name,hidden_size=self.hidden_size)
        from kernels.model.unet_encoder_prepared import prepare_plain_unet
        return prepare_plain_unet(model,rows,profile=self.name,hidden_size=self.hidden_size)
moderngena_base_unet=UNetProfile('moderngena_base_unet',768)
moderngena_large_unet=UNetProfile('moderngena_large_unet',1024)
moderngena_base_rmt_unet=UNetProfile('moderngena_base_rmt_unet',768,'rmt')
moderngena_large_rmt_unet=UNetProfile('moderngena_large_rmt_unet',1024,'rmt')
moderngena_base_amt_unet=UNetProfile('moderngena_base_amt_unet',768,'amt')
moderngena_large_amt_unet=UNetProfile('moderngena_large_amt_unet',1024,'amt')
gena_base_unet=UNetProfile('gena_base_unet',768,'gena')
gena_large_unet=UNetProfile('gena_large_unet',1024,'gena')
__all__=['moderngena_base_unet','moderngena_large_unet','moderngena_base_rmt_unet','moderngena_large_rmt_unet','moderngena_base_amt_unet','moderngena_large_amt_unet','gena_base_unet','gena_large_unet']
