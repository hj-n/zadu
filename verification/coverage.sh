#!/bin/sh
# Run from the repository root with the dev and torch extras installed.
set -eu
python -c "import torch"
python -m pytest -q --cov=zadu --cov=zaduvis --cov-report=

# Coverage cannot trace the bodies of compiled Numba kernels. Replay small
# gradient and optimizer checks in Python and retain the compiled run above.
NUMBA_DISABLE_JIT=1 python -m pytest -q --cov=zadu --cov-append --cov-report= \
    verification/test_training_api.py \
    verification/test_training_integration.py \
    verification/test_training_o11.py \
    verification/test_streaming_loss.py::test_directional_derivative_and_hessian
python -m coverage report --precision=2 --fail-under=85
