# FIRELINE model report

Source: wide:fireline.data.features

## Ignition serving decision

Served estimator: lightgbm on new features.
Rule: Serve LightGBM only if new-feature ROC-AUC and PR-AUC both exceed logistic
Previous pooled reference: {'lightgbm': {'roc_auc': 0.6366, 'pr_auc': 0.01176, 'brier': 0.007335, 'prevalence': 0.007403}, 'logistic_4_features': {'roc_auc': 0.6412, 'pr_auc': 0.01156, 'brier': 0.00734, 'prevalence': 0.007403}}

## Validation metrics

| feature_set | estimator | model | roc_auc | pr_auc | brier | prevalence | oof_rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| previous_pooled_reference | lightgbm | legacy_pooled_lightgbm | 0.6366 | 0.01176 | 0.007335 | 0.007403 | 978524 |
| previous_pooled_reference | logistic | legacy_pooled_logistic_4_features | 0.6412 | 0.01156 | 0.00734 | 0.007403 | 978524 |
| old | lightgbm | old_lightgbm | 0.6337 | 9.877e-05 | 6.201e-05 | 6.201e-05 | 127757 |
| old | logistic | old_logistic | 0.6201 | 9.321e-05 | 6.201e-05 | 6.201e-05 | 127757 |
| new | lightgbm | new_lightgbm | 0.8689 | 0.0003914 | 6.199e-05 | 6.201e-05 | 127757 |
| new | logistic | new_logistic | 0.8222 | 0.0002596 | 6.2e-05 | 6.201e-05 | 127757 |
| temporal | lightgbm | temporal_danger | 0.8593 | 0.8015 | 0.1369 | 0.3438 | 2293 |

## Top ignition features (gain)

| feature | gain | split | gain_share |
| --- | --- | --- | --- |
| month_sin | 81.11 | 179 | 0.4119 |
| month_cos | 70.99 | 192 | 0.3605 |
| elevation_m | 16.1 | 284 | 0.08176 |
| dist_to_cropland_m | 8.163 | 282 | 0.04145 |
| dist_to_water_m | 6.233 | 219 | 0.03165 |
| frac_wc30 | 5.055 | 100 | 0.02567 |
| slope_deg | 3.765 | 139 | 0.01912 |
| dist_to_built_m | 3.238 | 176 | 0.01645 |
| frac_wc10 | 1.133 | 37 | 0.005754 |
| aspect_cos | 0.6711 | 37 | 0.003408 |

## Top temporal features (gain)

| feature | gain | split | gain_share |
| --- | --- | --- | --- |
| soil_moisture | 8197 | 262 | 0.3766 |
| rh_pct | 3983 | 196 | 0.183 |
| vpd_kpa | 2742 | 217 | 0.1259 |
| doy_cos | 1855 | 298 | 0.08522 |
| doy_sin | 1742 | 291 | 0.08002 |
| temp_c | 1085 | 244 | 0.04985 |
| wind_dir_deg | 798.9 | 222 | 0.0367 |
| wind_speed_ms | 712.3 | 194 | 0.03273 |
| rain_mm | 573.4 | 149 | 0.02634 |
| days_since_rain | 79.64 | 27 | 0.003659 |
