"""Where the repository keeps things. Every path the code uses comes from here.

  ROOT     the llm/ directory (this package's parent)
  HW       hw/: RTL, bring-up designs, constraints, testbenches
  RTL      hw/rtl/: the chip's synthesizable sources
  INCLUDE  hw/rtl/include/: generated headers (isa_fields.svh) and shared defines
  SIM      hw/sim/: testbenches and simulation models
  BUILD    build/ (or $TLLM_BUILD): bitstreams, logs, test vectors - not tracked
  CACHE    cache/ (or $TLLM_CACHE): downloaded checkpoints and datasets - not
           tracked; tllm/models/fetch.py fills it at pinned revisions
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HW = ROOT / "hw"
RTL = HW / "rtl"
INCLUDE = RTL / "include"
SIM = HW / "sim"
BUILD = os.environ.get("TLLM_BUILD", str(ROOT / "build"))
CACHE = os.environ.get("TLLM_CACHE", str(ROOT / "cache"))
