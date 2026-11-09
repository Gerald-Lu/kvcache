from .full import FullCache
from .h2o import H2O
from .kivi import KIVI
from .streaming import StreamingLLM
from .tiered import Tiered

REGISTRY = {"full": FullCache, "streaming": StreamingLLM, "h2o": H2O, "kivi": KIVI, "tiered": Tiered}


def make_policy(name, **kwargs):
    return REGISTRY[name](**kwargs)
