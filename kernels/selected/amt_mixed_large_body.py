"""Large prepared composition; keeps the qualified Base implementation frozen."""
from contextlib import contextmanager,ExitStack
from .amt_mixed_body import MixedAMTBody
from .core import method
from kernels.model.amt_projection import CorrectedProjection
from kernels.model.amt_rope16 import RopeHaloAttention

class CorrectedPrefixProjection(CorrectedProjection):
    def scope(self,predicate=None,**kwargs):
        return super().scope(predicate=lambda:True,**kwargs)

class LargeMixedAMTBody(MixedAMTBody):
    def __init__(self,*args,dpfp=None,rope_kernel=None,**kwargs):
        super().__init__(*args,**kwargs);self.dpfp=dpfp
        if self.compact_first:self.halo=RopeHaloAttention(self,rope_kernel,enabled=True)
    @contextmanager
    def scope(self):
        with super().scope(),ExitStack() as stack:
            if self.dpfp is not None:
                for layer in self.layers:
                    previous=layer.phi;layer.phi=self.dpfp
                    stack.callback(setattr,layer,'phi',previous)
            yield
