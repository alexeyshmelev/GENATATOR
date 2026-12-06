"""One selected prepared recipe per configured transcript classifier profile."""
import functools,weakref
from .inventory import PROFILES,get_profile
_FACTORIES=weakref.WeakKeyDictionary()

class SelectedProfile:
    def __init__(self,name):self.profile=get_profile(name)
    def __call__(self,factory):
        @functools.wraps(factory)
        def create(*args,**kwargs):
            model=factory(*args,**kwargs);_FACTORIES[model]=self.profile.name;return model
        return create
    def prepare(self,model,rows):return prepare(model,rows,profile=self.profile.name)
    def trainer_options(self,model,training_args):
        from .training_api import trainer_options
        return trainer_options(model,training_args,profile=self.profile.name)

def prepare(model,rows,*,profile=None):
    from .registry import prepare_selected
    return prepare_selected(model,get_profile(profile or _FACTORIES[model]),rows)

for _name in PROFILES:globals()[_name]=SelectedProfile(_name)
__all__=['prepare','PROFILES','get_profile']+list(PROFILES)
