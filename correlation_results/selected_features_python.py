# Features selected through correlation analysis
# Generated automatically based on correlation_results files

# Features for 2019 (ordered by correlation with target)
year_2019_exogs_corr = ["temperatura_ar_c", "radiacao_global_kj_m2", "vento_velocidade_ms", "umidade_relativa_pct", "temperatura_orvalho_c", "pressao_atm_mb", "bandeira_numeric", "pld_mensal_reais_mwh"]

# Features for 2021 (ordered by correlation with target)
year_2021_exogs_corr = ["temperatura_ar_c", "vento_velocidade_ms", "umidade_relativa_pct"]

# Features for 2023 (ordered by correlation with target)
year_2023_exogs_corr = ["temperatura_ar_c", "umidade_relativa_pct", "vento_velocidade_ms", "pressao_atm_mb", "pld_mensal_reais_mwh", "temperatura_orvalho_c"]

# Features for 2019 (alphabetical order)
year_2019_exogs = ["bandeira_numeric", "pld_mensal_reais_mwh", "pressao_atm_mb", "radiacao_global_kj_m2", "temperatura_ar_c", "temperatura_orvalho_c", "umidade_relativa_pct", "vento_velocidade_ms"]

# Features for 2021 (alphabetical order)
year_2021_exogs = ["temperatura_ar_c", "umidade_relativa_pct", "vento_velocidade_ms"]

# Features for 2023 (alphabetical order)
year_2023_exogs = ["pld_mensal_reais_mwh", "pressao_atm_mb", "temperatura_ar_c", "temperatura_orvalho_c", "umidade_relativa_pct", "vento_velocidade_ms"]

# Common features across all years
common_exogs = ["temperatura_ar_c", "umidade_relativa_pct", "vento_velocidade_ms"]

# Union of all features
all_exogs = ["bandeira_numeric", "pld_mensal_reais_mwh", "pressao_atm_mb", "radiacao_global_kj_m2", "temperatura_ar_c", "temperatura_orvalho_c", "umidade_relativa_pct", "vento_velocidade_ms"]
