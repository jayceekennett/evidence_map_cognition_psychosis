# Factors Investigated in Relation to Cognitive Function in Psychosis Research:Code and Data for A Systematic Evidence Map and Prioritisation Exercise

This repository contains the data and code used for Friedrich et al (2025) [DOI], 
an evidence map of the factors investigated in relation to cognitive function in psychosis.

This repository contains a static version of the live evidence map, hosted on 
EPPI-Visualiser[https://eppi.ioe.ac.uk/eppi-vis/Review/Index/922]. It contains Python code for 
cleaning an EPPI-Reviewer JSON export and producing descriptive results exports, cross-tabulation matrices, 
figures, and the values used in the manuscript.


## Requirements
The code uses Python 3 and uses the packages: polars, numpy, matplotlib, scipy


## Running the code
Run the scripts from the repository root so that the relative `data/`, `output/`, `frequencies/`, `result/`, and `plots/` paths resolve correctly
Using `main.py` runs the entire workflow, calling the file  `"data/All coding for Data for EM Visualiser.json"`


The responsibilities of each file in the repository are:

- **JSON parsing / restructuring:** `cleaning_utils.py`, `em_classes.py`
- **evidence-map analysis:** `em_utils.py`
- **figures:** `draw_plots.py`
- **overall orchestration:** `main.py`


## Generated outputs

Running the code using `main.py` produces the following .csv, .txt. and .png outputs.

### `output/`

| File | Description |
|---|---|
| `pubs_per_year.csv` | Number of publications/study records by year |
| `n_studies_per_factor.csv` | Number of studies per individual factor |
| `n_studies_per_factor_category.csv` | Number of studies per factor category |
| `n_studies_per_outcome.csv` | Number of studies per individual cognitive outcome |
| `n_studies_per_outcome_category.csv` | Number of studies per cognitive-outcome category |
| `subcategory_matrix.csv` | Individual factor × individual outcome study counts |
| `factor_category_matrix.csv` | Factor category × individual outcome study counts |
| `outcome_category_matrix.csv` | Individual factor × outcome category study counts |
| `category_matrix.csv` | Factor category × outcome category study counts |
| `sample_size_categories.csv` | Sample-size descriptives for each factor/outcome category |
| `study_sample_size_n_fcats.csv` | Psychosis sample size and number of factor categories per study |
| `study_sample_size_n_outcats.csv` | Psychosis sample size and number of outcome categories per study |
| `descriptives.csv` | Descriptives for studies per category and categories per study |
| `prioritisation_descriptives.csv` | Descriptives for each prioritisation variable |
| `factor_categories_agg_by_year.csv` | Factor-category counts by publication year |
| `outcome_categories_agg_by_year.csv` | Outcome-category counts by publication year |

### `frequencies/`

Generated from the study-characteristic coding in the EPPI export:

- `control_conditions.csv`
- `psychosis_conditions.csv`
- `study_designs.csv`
- `sample_sizes.csv`

### `result/summary.txt`

A plain-text summary containing the number of studies, numbers of factors and outcomes, publication-year range, studies per factor/outcome category, and summary statistics for the number of categories measured per study.

### `plots/`

`draw_plots.draw_main()` currently generates:

- `studies_per_factor_category.png` — studies per factor category;
- `studies_per_outcome_category.png` — studies per outcome category;
- `pubs_per_year_double.png` — annual and cumulative publications;
- `n_per_category.png` — total psychosis sample size by factor/outcome category;
- `categories_heatmap.png` — factor-category × outcome-category study-count heatmap;
- `factor_category_heatmap.png` — factor-category counts by year;
- `outcome_category_heatmap.png` — outcome-category counts by year;
- `prioritisation_results.png` — mean prioritisation scores with SD error bars; and
- `frequencies_double.png` — side-by-side factor- and outcome-category frequency plots.



This project is licensed under the terms of the Creative Commons Attribution 4.0 International license (CC-BY 4.0) (https://creativecommons.org/licenses/by/4.0/). 


