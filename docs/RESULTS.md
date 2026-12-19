## FIRELINE comparison: run `final`

### Steady wind (n = 30 seeds per scenario, mean ± 95% CI)

| Metric | No intervention | Greedy baseline | Optimised | Opt vs none | Opt vs greedy | Paired opt − greedy [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Burned area (ha) | 573.6 ± 174.8 | 463.6 ± 154.5 | 307.7 ± 117.7 | -46.4% | -33.6% | -155.8 [-275.1, -36.6] * |
| Containment time (min) | 609.3 ± 65.7 | 477.7 ± 67.0 | 374.0 ± 72.4 | -38.6% | -21.7% | -103.7 [-162.8, -44.6] * |
| Resources used | 0.0 ± 0.0 | 151.3 ± 30.2 | 136.3 ± 33.9 | n/a | -9.9% | -15.0 [-41.5, +11.5] |
| Travel (km) | 0.0 ± 0.0 | 46.7 ± 5.3 | 46.0 ± 8.3 | n/a | -1.6% | -0.7 [-7.0, +5.6] |

`*` = paired 95% CI excludes 0. Resources/travel are 0 for no intervention, so % vs none is n/a.

### Mid-run wind shift (adaptability) (n = 30 seeds per scenario, mean ± 95% CI)

| Metric | No intervention | Greedy baseline | Optimised | Opt vs none | Opt vs greedy | Paired opt − greedy [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Burned area (ha) | 1296.7 ± 190.6 | 873.2 ± 197.5 | 673.5 ± 234.0 | -48.1% | -22.9% | -199.8 [-392.2, -7.3] * |
| Containment time (min) | 664.0 ± 65.5 | 590.7 ± 82.2 | 471.0 ± 95.4 | -29.1% | -20.3% | -119.7 [-185.9, -53.5] * |
| Resources used | 0.0 ± 0.0 | 187.2 ± 32.7 | 152.2 ± 33.6 | n/a | -18.7% | -35.0 [-58.1, -11.9] * |
| Travel (km) | 0.0 ± 0.0 | 56.2 ± 7.5 | 61.3 ± 12.6 | n/a | +9.1% | +5.1 [-3.5, +13.8] |

`*` = paired 95% CI excludes 0. Resources/travel are 0 for no intervention, so % vs none is n/a.

_Source: `python -m fireline.pipeline --raw data/raw --run final` (6m10s, real Ooty grid, real physics, LightGBM ignition layer). Paired CI = same seeds, ignition and weather for both policies._
