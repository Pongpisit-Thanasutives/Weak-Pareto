# Expanded matched denoising comparison

FADE, 10% multiplicative uniform noise, five paired seeds (0–4), 70 fits. Order polishing is disabled. Both libraries receive identical preprocessed arrays and use the same selection settings. Final coefficients are refitted at exact selected orders using all valid rows. Values are means ± sample standard deviations.

| Arm | Form | Support | Complete | e_beta | e_xi | Selection fit | Final fit |
|---|---|---:|---:|---:|---:|---:|---:|
| Gaussian 0 | strong | 0/5 | 0/5 | — | — | 0.8424 ± 0.0021 | 0.8424 ± 0.0020 |
| Gaussian 0 | weak | 5/5 | 5/5 | 0.0766 ± 0.0312 | 0.1314 ± 0.0654 | 0.0224 ± 0.0011 | 0.0224 ± 0.0011 |
| Gaussian 1 | strong | 0/5 | 0/5 | — | — | 0.3347 ± 0.0034 | 0.3346 ± 0.0034 |
| Gaussian 1 | weak | 5/5 | 5/5 | 0.0758 ± 0.0275 | 0.1823 ± 0.0915 | 0.0206 ± 0.0011 | 0.0206 ± 0.0011 |
| Gaussian 2 | strong | 0/5 | 0/5 | — | — | 0.1515 ± 0.0035 | 0.1515 ± 0.0035 |
| Gaussian 2 | weak | 5/5 | 5/5 | 0.0603 ± 0.0194 | 0.1900 ± 0.0887 | 0.0173 ± 0.0010 | 0.0173 ± 0.0010 |
| Gaussian 3 | strong | 5/5 | 1/5 | 0.1813 ± 0.0459 | 0.4365 ± 0.1291 | 0.0677 ± 0.0024 | 0.0677 ± 0.0024 |
| Gaussian 3 | weak | 5/5 | 5/5 | 0.0528 ± 0.0200 | 0.2004 ± 0.0891 | 0.0149 ± 0.0013 | 0.0149 ± 0.0013 |
| Gaussian 4 | strong | 5/5 | 5/5 | 0.0855 ± 0.0434 | 0.1844 ± 0.1004 | 0.0480 ± 0.0018 | 0.0480 ± 0.0018 |
| Gaussian 4 | weak | 5/5 | 5/5 | 0.0476 ± 0.0224 | 0.2116 ± 0.0823 | 0.0136 ± 0.0016 | 0.0137 ± 0.0016 |
| Gaussian 6 | strong | 5/5 | 4/5 | 0.1026 ± 0.0465 | 0.2342 ± 0.1287 | 0.0531 ± 0.0009 | 0.0531 ± 0.0009 |
| Gaussian 6 | weak | 5/5 | 5/5 | 0.0514 ± 0.0271 | 0.2532 ± 0.0760 | 0.0132 ± 0.0017 | 0.0132 ± 0.0017 |
| NLM | strong | 3/5 | 0/5 | 0.3122 ± 0.0070 | 1.1316 ± 0.0023 | 0.7685 ± 0.0786 | 0.7685 ± 0.0786 |
| NLM | weak | 5/5 | 5/5 | 0.0852 ± 0.0488 | 0.1161 ± 0.0708 | 0.0263 ± 0.0014 | 0.0263 ± 0.0014 |

Order and coefficient errors are conditioned on correct support. Complete recovery also requires the correct temporal branch and absolute order errors ≤0.15; it does not require a coefficient-error cutoff. Selection fit is the all-row residual of the training-fitted model with interpolated operators. Final fit uses exact-order operators and the common all-row coefficient refit. These fit residuals are not held-out prediction errors and are comparable only within a formulation.

| Arm | Noiseless filtering distortion | Denoised-field error |
|---|---:|---:|
| Gaussian 0 | 0.0000 ± 0.0000 | 0.0579 ± 0.0002 |
| Gaussian 1 | 0.0036 ± 0.0000 | 0.0169 ± 0.0004 |
| Gaussian 2 | 0.0124 ± 0.0000 | 0.0151 ± 0.0004 |
| Gaussian 3 | 0.0264 ± 0.0000 | 0.0272 ± 0.0004 |
| Gaussian 4 | 0.0447 ± 0.0000 | 0.0450 ± 0.0004 |
| Gaussian 6 | 0.0904 ± 0.0000 | 0.0906 ± 0.0004 |
| NLM | 0.0067 ± 0.0000 | 0.0470 ± 0.0001 |

The noiseless diagnostic applies the same fixed denoising arm to the clean field (for NLM, preserving the observed-data sigma estimate); it does not treat noisy reconstruction error as filtering bias. Truth is used only for reporting, never for tuning.

The archived run-level records include original validation scores and coefficient errors before and after refitting. Input arrays, hashes, all settings, source hashes, and a source snapshot are retained under `results/revised/revision_smoothing_matched`.
