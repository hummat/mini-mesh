"""Settings for the whole test run."""

import os

# One BLAS thread per process: the arrays here are small, and with a thread per core the tests and
# the scripts they start contend for the CPU. Set before anything imports numpy.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
