from exo.worker.engines.mlx.patches.opt_batch_gen import apply_batch_gen_patch
from exo.worker.engines.mlx.patches.standard_yarn_rope import patch_yarn_rope
from exo.worker.engines.mlx.patches.wired_limit_off import (
    install as install_wired_limit_off,
)

_applied = False


def apply_mlx_patches() -> None:
    global _applied
    if _applied:
        return
    _applied = True
    # Before anything can set a wired limit (model load, BatchGenerator).
    install_wired_limit_off()
    patch_yarn_rope()
    apply_batch_gen_patch()
