# China Stroke and Dementia Model

Model code for a study of intensive blood-pressure control, lipid lowering, stroke, and dementia in China.

## Model

The model follows China's population aged 40 years and older by sex and single year of age, in monthly steps. Living states combine eligibility for intensive blood-pressure control, stroke history (none, recent, or earlier), and dementia; death is absorbing. Rates come from, or are calibrated to, United Nations population and mortality estimates and national data on stroke, dementia, and hypertension. The effects of intensive blood-pressure control on stroke, dementia onset, and death are obtained by simulating the population of the China Rural Hypertension Control Project (CRHCP) and are scaled to the achievable reduction in systolic blood pressure. Lipid lowering affects dementia only through stroke. National projections run from July 1, 2026, to June 30, 2050, and lifetime outcomes are calculated for cohorts aged 40 and 60 years. The main and alternative natural histories differ in the proportion of first strokes that are fatal. The model equations and assumptions will be given in the accompanying article.

## Install

Use Python 3.14.7. Create and activate a virtual environment from the repository root.

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
```

On POSIX, activate it with `source .venv/bin/activate`. Then run the following commands.

```shell
python -m pip install -r requirements.txt
python -m charls.build_inputs --charls-dir /path/to/charls
```

The model folder contains the model components: inputs, monthly state transitions, calibration of the natural history, simulation of the trial, intervention scenarios, lifetime calculations, and parameter draws for the uncertainty analysis. The scripts that run the full set of analyses and write the result tables will be added on publication.

## Inputs

| File | Contents, source and terms |
| --- | --- |
| `A4_eligible_support.csv` | Weighted numbers of adults and of adults eligible for intensive blood-pressure control, by sex and age group, aggregated from the SUPPORT synthetic population dataset (Liu Q, Guo Y, Lu M, et al. Sci Data 2026; 13: 832; data at doi:10.5281/zenodo.17406895), CC BY 4.0. Used only in one sensitivity analysis. |
| `A7_stroke_history.csv` | Self-reported stroke history by sex, age and residence, aggregated from CHARLS 2015. |
| `B1_calibration.csv` | Numerical starting values for the trial solver, derived from aggregate [CRHCP](https://www.nature.com/articles/s41591-025-03616-8) results. |
| `C2_eligible_ratio.csv` | Blood pressure eligibility and measured pressure in CHARLS 2015. |
| `C4_rate_ratios.csv` | Aggregate stroke and mortality rate ratios from Harmonized CHARLS Version D. |
| `C7_eligible_ratio_adjusted.csv` | CHARLS 2015 eligibility with prespecified systolic pressure adjustments. |
| `C8_htn_eligibility_crosstab.csv` | Weighted cross-tabulation of hypertension and treatment eligibility in CHARLS 2015. |
| `C9_eligible_ckd.csv` | Eligibility by chronic kidney disease definition, using CHARLS 2015 and Harmonized CHARLS Version D. |
| `external_inputs_literature.csv` | Age-specific dementia prevalence from [Jia et al. (2020)](https://doi.org/10.1016/S2468-2667(20)30185-7), and the prevalence ratio of dementia in stroke survivors from the authors' analysis of the 2018 CHARLS Harmonized Cognitive Assessment Protocol. |
| `WPP2024_China_cells.csv` | Single-age population and deaths from United Nations, Department of Economic and Social Affairs, Population Division (2024), *World Population Prospects 2024*, Online Edition, CC BY 3.0 IGO. |

The aggregate tables are bundled. CHARLS individual-level data require registration through [CHARLS](https://charls.pku.edu.cn) and are absent from the repository. To regenerate the six CHARLS tables, put the licensed Wave 2 PSU, Wave 3 survey and examination modules, Wave 4 sample information, and Harmonized Version D files in their original subdirectories beneath the path supplied to `--charls-dir`. The aggregate builder defaults to `results/charls_inputs/` and accepts `--output`.

## Citation and terms

See [CITATION.cff](CITATION.cff) to cite this work. The code uses the [MIT license](LICENSE). See [DATA_LICENSE.md](DATA_LICENSE.md) for input attribution and data access terms.
