"""
SigLIP2 Ray Actor 实现
"""
import ray
from engine import SigLIP2Engine


@ray.remote(num_gpus=1, num_cpus=8)
class SigLIP2Actor(SigLIP2Engine):
    """SigLIP2 特征提取 Ray Actor"""
    pass
