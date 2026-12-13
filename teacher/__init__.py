"""What exists only for the teacher (3.0c's network): its statement of inputs. Leaves with the teacher; nothing in game/ imports it."""

# (3.0g G1a) Each seat's numbers the same to the bit whatever the other rows of a batch are and wherever the row sits in it: Intel MKL's
# strict reproducible mode (MKL_CBWR "AUTO,STRICT"). Without it a row's matrix products on the CPU change in their last bits with the
# batch's size and the row's place (measured 2026-12-13, W-189: 3 to 5 different results for one row over batch sizes 1 to 300), so a match's
# play would depend on the other matches of its game and a copy of a match would not play as its source. MKL reads it at its first call:
# set here, before any network of this package runs (the trainer, the checks, the server import teacher first). Its cost: none measured
# (20 products of 10,080 x 512 by 512: 0.194 s against 0.198 s).
import os as _os

_os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
