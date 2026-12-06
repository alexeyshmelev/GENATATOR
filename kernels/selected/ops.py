"""Exact previously developed residual/norm and GeGLU capture operations."""
from contextlib import contextmanager,ExitStack
from .core import method

@contextmanager
def residual_scope(encoder,leaf):
    layers=tuple(encoder.layers);carry=[None]
    with ExitStack() as stack:
        for index,layer in enumerate(layers):
            def forward(owner,hidden_states,*args,_index=index,**kwargs):
                attention_input=owner.attn_norm(hidden_states) if _index==0 else carry[0]
                attention=owner.attn(attention_input,**kwargs)
                rounded,normalized=leaf.call(hidden_states,attention[0],owner.mlp_norm.weight)
                branch=owner.mlp(normalized)
                if _index+1==len(layers):hidden=rounded+branch
                else:hidden,carry[0]=leaf.call(rounded,branch,layers[_index+1].attn_norm.weight)
                return (hidden,)+attention[1:]
            stack.enter_context(method(layer,'forward',forward))
        yield

@contextmanager
def geglu_scope(encoder,leaves):
    with ExitStack() as stack:
        for layer in encoder.layers:
            def forward(owner,hidden):return owner.Wo(owner.drop(leaves.geglu(owner.Wi(hidden))))
            stack.enter_context(method(layer.mlp,'forward',forward))
        yield
