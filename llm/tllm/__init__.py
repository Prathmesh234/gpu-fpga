"""TLLM: the software side of an LLM inference chip for the Tang Nano 20K FPGA.

Subpackages
  isa        instruction set: encoding, field layout (generates the RTL header)
  arith      bit-exact fp32 arithmetic used by the chip (round-to-nearest-even,
             flush-to-zero) - shared by the reference simulator and the tests
  iss        instruction-set simulator: a bit-exact model of the whole chip,
             the specification the RTL is verified against
  compiler   model checkpoint -> chip program + SDRAM image + host weight stream
  host       the Mac side at run time: USB link, resident and streamed runtimes
  models     float reference models (llama2.c, BitNet b1.58), quantization,
             datasets
  paths      where the repository keeps builds, downloads and RTL
  testing    small synthetic models and stream encoders used by the tests
"""
