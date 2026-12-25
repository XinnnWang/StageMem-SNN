# Third-party dependencies

The StageMem source code is distributed under the MIT License. The following runtime dependencies are not bundled in this repository and retain their own licenses.

## SpikingJelly

- Package: `spikingjelly==0.0.0.0.14`
- Project: <https://github.com/fangwei123456/spikingjelly>
- Use in StageMem: stateful SNN module interfaces, surrogate gradients, network-state reset, and CuPy/CUDA extension utilities
- License shipped with version 0.0.0.0.14: Open-Intelligence Open Source License Version 1.0

Users must review and comply with the license supplied by the installed SpikingJelly distribution, including conditions applicable to redistribution or commercial use.

## Other dependencies

PyTorch, CuPy, NumPy, SciPy, scikit-learn, MNE-Python, h5py, einops, and Matplotlib are installed separately through the Python environment. Their respective upstream licenses apply.

No source code for EEGNet, FBCNet, DBConformer, LiaoSNN, or SnnForMI is included in this repository.
