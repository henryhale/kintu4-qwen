import gc
import sys

def free(*names):
    """Delete the caller's named globals (missing names are ignored), then release RAM and the CUDA cache."""

    caller_globals = sys._getframe(1).f_globals
    for n in names:
        caller_globals.pop(n, None)

    gc.collect()

    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
