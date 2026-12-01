"""CPU and address-space budget for standalone offline training commands."""
import sys

from . import backend


def limit_training_memory():
    if sys.platform != "linux":
        raise ValueError("bounded training requires Linux for the address-space limit")
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    ceiling = min([512 * 1024**2] + [n for n in (soft, hard) if n != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (ceiling, hard))
    backend.set_threads(1)
    return ceiling
