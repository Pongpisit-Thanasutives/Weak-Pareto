# Focused NLM--Weak results

All twenty fields recover the correct support and temporal branch. Complete recovery is16/20, versus17/20 for raw Weak-Pareto and18/20 for the previously fixed Gaussian-pointwise method.

| Weak NLM quantity | Mean | Sample SD |
|---|---:|---:|
| e_alpha | 0.0042043804 | 0.0035947963 |
| e_beta_max | 0.0813183400 | 0.0633331167 |
| e_xi_max | 0.1239859751 | 0.1217941105 |
| e_xi_l2 | 0.0934952300 | 0.0911690204 |

| Paired difference (comparator minus weak NLM) | Mean | Exploratory95% paired-t interval |
|---|---:|---:|
| weak_raw | 0.0014900026 | [-0.0167104693, 0.0196904744] |
| strong_gaussian4 | 0.0426155805 | [-0.0131734590, 0.0984046200] |

All twenty pairs qualify for each coefficient comparison. Positive differences favour NLM weak. Intervals are exploratory and not adjusted for the two comparisons. Both include zero.

The smaller five-run NLM coefficient-error mean did not become a clear improvement on these twenty observations. Raw weak and NLM weak have nearly identical mean maximum coefficient errors; NLM has one fewer complete recovery. These data support retaining raw observations as the simpler default, while making optional denoising available. They do not show that preprocessing never helps or that either method is generally superior.
