# New-noise confirmation: fixed raw weak versus Gaussian-4 pointwise

Twenty new paired noise/search seeds (100–119), one fixed FADE trajectory, 10% multiplicative-uniform amplitude. The comparison and paired-t interval were frozen before any confirmation fit. No new preprocessing, search or weak-window choices were made.

| Method | Support | Complete | e_alpha | e_beta_max | e_xi_max | e_xi_l2 |
|---|---:|---:|---:|---:|---:|---:|
| Weak, raw | 20/20 | 17/20 | 0.0034 ± 0.0033 | 0.0667 ± 0.0641 | 0.1255 ± 0.1368 | 0.0903 ± 0.1003 |
| Pointwise, Gaussian 4 | 20/20 | 18/20 | 0.0120 ± 0.0032 | 0.0844 ± 0.0539 | 0.1666 ± 0.1259 | 0.0922 ± 0.0770 |

Errors are means ± sample standard deviations, conditional on each method’s correct support/powers. Complete recovery uses the existing branch/identity/order criteria and no coefficient-error cutoff.

The primary paired difference is pointwise minus weak e_xi_max on **20/20** pairs with jointly correct support: mean **0.041126**, sample SD **0.141783**, paired-t 95% CI **[-0.02523, 0.10748]** (df=19). Positive differences favour raw weak. This is an approximate, support-conditioned interval for this single trajectory.

All twenty pairs qualify; no identification failures are omitted from the primary coefficient comparison.

Raw weak has smaller maximum relative coefficient error in 14 pairs; pointwise in 6; ties 0.

| Method | Support Wilson 95% interval | Complete Wilson 95% interval |
|---|---:|---:|
| Weak, raw | [0.8389, 1.0000] | [0.6396, 0.9476] |
| Pointwise, Gaussian 4 | [0.8389, 1.0000] | [0.6990, 0.9721] |

These are twenty independent noise realizations of one fixed underlying trajectory, not twenty initial conditions. The pointwise width was fixed from the earlier sweep; its success here does not establish an automatic or optimal bandwidth rule. Weak windows remain hyperparameters. The first five seeds are not pooled into this confirmation.

## Suggested concise manuscript paragraph

In a confirmation using 20 new paired noise realizations of the same FADE trajectory, raw weak and Gaussian-width-4 pointwise identification recovered the complete operator in 17/20 and 18/20 runs, respectively. Their mean maximum relative coefficient errors were 0.1255 ± 0.1368 and 0.1666 ± 0.1259. On the 20 pairs with jointly correct support, the prespecified pointwise-minus-weak difference was 0.0411 (paired-t 95% interval [-0.0252, 0.1075]). The comparison supports a conclusion for this fixed trajectory and preprocessing choice; it does not establish universal superiority or remove the need to choose weak test windows.
