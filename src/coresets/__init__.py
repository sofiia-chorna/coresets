from . import io
from ._version import __version__
from .cuda import accrete as accrete_cuda
from .cuda import warmup_fast_fps
from .cuda.fps import fps as fps_cuda
from .cuda.multi import accrete_sharded, compute_shard_layout, fps_sharded
from .io import load_result, save_result
from .pytorch.accrete import accrete as accrete_python
from .pytorch.fps import fps


# tensors on a gpu use the cuda kernels, tensors on the cpu use plain pytorch
def accrete(X_anchor, X_candidates, anchor_order, max_level=None, **options):
    if X_anchor.is_cuda:
        return accrete_cuda(X_anchor, X_candidates, anchor_order, max_level, **options)

    return accrete_python(X_anchor, X_candidates, anchor_order, max_level, **options)


__all__ = [
    "accrete",
    "accrete_sharded",
    "fps",
    "fps_cuda",
    "fps_sharded",
    "compute_shard_layout",
    "warmup_fast_fps",
    "save_result",
    "load_result",
    "io",
]
