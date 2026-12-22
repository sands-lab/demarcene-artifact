"""Pure-Python canonical topology generators for Experiment E4 (Purdue Enterprise & F10 DC)."""

from experiments.cocoon.topologies.gen_f10 import generate_f10_topology
from experiments.cocoon.topologies.gen_purdue import generate_purdue_topology

__all__ = ["generate_purdue_topology", "generate_f10_topology"]
