# ADE and FADE fields

The integer-order ADE control uses `Convection_diffusion.dat`. The fractional advection–dispersion benchmark uses `tsfade_fft.dat`. Both come from the dataset directory accompanying Yu et al., *Nonlinear Dynamics* 113 (2025), 24557–24577 ([article](https://doi.org/10.1007/s11071-025-11373-z), [pinned dataset](https://github.com/yxn1019/FDE_discovery/tree/61179b6836ba5483177d3735c4cccc3a8ebb036b/dataset)). The pinned source supplies no explicit redistribution licence for these fields. Obtain them from the authors' repository before running the examples, tests or paper benchmarks that read them.

From the project root, run:

```bash
python scripts/fetch_benchmark_data.py
```

For offline use, copy the two original files into this directory and run `python scripts/fetch_benchmark_data.py --check-only`. An existing file with an unexpected digest is preserved. Each file contains 288,300 bytes.

| Filename | SHA-256 |
| --- | --- |
| `Convection_diffusion.dat` | `6d5df04b8be746cf703865e8b444fbd8d61338e0f4f8e6ce00509cd199c0777e` |
| `tsfade_fft.dat` | `cdec8fadbad94fad798b9e106e97f6846d181495f34e6126a45e2fb542d34dc4` |

The smoothing experiments use 75 local input archives derived from the FADE field. The repository includes their checksums. The [README](../README.md) gives the restoration command and its numerical dependencies.

The synthetic one- and two-dimensional generators do not require these files. The frozen-soil fit uses two additional [external measurements](../external_data/frozen_soil/README.md).
