#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jayceekennett
"""
import em_utils as em
from cleaning_utils import clean_json, load_sample_size_df
import polars as pl
from pathlib import Path
from draw_plots import draw_main

# ---------------------------
# standardise factor/outcome names
# ---------------------------

codes_to_change = {
    "Factors\\Physical Health\\Physical Comorbidity\\Fatigue" : "Comorbid Fatigue",
    "Factors\\Substance Use\\Substance Use" : "Substance Use (subcode)",
     "Factors\\Metabolic\\Exercise\\Exercise" : "Exercise (subcode)",
    "Factors\\Stressful Life Events\\Childhood Issues\\Aggression" : "Childhood Aggression",
    "Factors\\Physical Health\\Physical Comorbidity\\Brain Injury" : "Comorbid Brain Injury",
    "Factors\\Physical Health\\Physical Comorbidity\\Narcolepsy" : "Comorbid Narcolepsy",
    "Factors\\Substance Use\\Cannabis\\Cannabis Use Disorder" : "Cannabis Use Disorder Diagnosis",
    "Factors\\Psychopathology\\Psychiatric Comorbidity\\Schizotypal PD" : "Comorbid Schizotypal PD",
    "Factors\\Blood Markers\\Metabolites (Serum)\\Lactic Acid\\Lactic Acid" : "Lactic Acid (subcode)",
    "Factors\\Metabolic\\Metabolic Syndrome": "Metabolic Syndrome (subcode)"}

codes_to_change = {k: v.lower() for k, v in codes_to_change.items()}


def main(path: str | Path) -> None:
    # ---------------------------
    # load data
    # ---------------------------
    path = "data/All coding for Data for EM Visualiser.json"
    path2 = "data/EM_raw_sample_sizes.csv"
    df_unedited, coding_dict, code_registry, all_studies = clean_json(path,
                                                                      codes_to_change,
                                                                      save_csv=True)
    
    df = pl.read_csv("data/full_coding_simple_names2026.csv", null_values="NA")
    sample_size_df = load_sample_size_df(path2)
    df = df.join(sample_size_df, on="short_title", how ="left")
    cdh = coding_dict.codes_hierarchy
    master = em.get_nested_dicts(cdh)
    
    test = em.get_descendants(master, "Factors")
    
    unique = []
    not_unique = []
    
    for f in test:
        if f not in unique:
            unique.append(f)
        else:
            not_unique.append(f)
    
    # ---------------------------
    # clean df
    # ---------------------------
    df = em.clean_df(df)
    
    
    # ---------------------------
    # define categories
    # ---------------------------
    factor_cols = em.get_descendants(master, "Factors")
    factor_cols.pop(0)
    outcome_cols = em.get_descendants(master, "Cognitive Outcomes")
    outcome_cols.pop(0)
    factor_categories, outcome_categories = em.get_categories(master, df)
    
    
    # ---------------------------
    # get counts
    # ---------------------------
    fcat_names = factor_categories.keys()
    outcat_names = outcome_categories.keys()
    
    factor_counts, outcome_counts = em.get_counts(df, outcat_names, fcat_names)
    
    factor_study_counts = pl.DataFrame(factor_counts,
                                       schema=factor_counts.keys()).transpose(include_header=True)
    
    outcome_study_counts = pl.DataFrame(outcome_counts,
                                        schema=outcome_counts.keys()).transpose(include_header=True)
    
    
    # ---------------------------
    # get per year and aggregated years
    # ---------------------------
    df_years, df_years_agg = em.get_pubs_per_year(df, write_csv = True)
    
    
    # ---------------------------
    # create/fill results
    # ---------------------------
    res = em.create_fill_result(df, master, all_studies, factor_counts, outcome_counts)
    
    
    # ---------------------------
    # prepare for aggregating
    # ---------------------------
    df_for_crosstab = em.prep_df_for_aggregating(df, 
                                              factor_cols, 
                                              outcome_cols, 
                                              factor_categories, 
                                              outcome_categories)
    
    # --------------------------- 
    # get dataframes
    # ---------------------------
    factor_df, factor_category_df, outcome_df, outcome_category_df = em.get_dfs_for_counting(
        df_for_crosstab, 
        factor_cols,
        outcome_cols,
        factor_categories,
        outcome_categories)
    
    
    # --------------------------- 
    # get sample sizes 
    # ---------------------------
    sample_size_categories, df2 = em.get_participants_per_category(df, 
                                                                   factor_category_df, 
                                                                   outcome_category_df,
                                                                   write_csv=True)
    
    
    
    # --------------------------- 
    # save matrices and study counts dfs for plotting - optional (returns None)
    # ---------------------------
    em.get_matrices_and_study_counts(factor_df, 
                                     factor_category_df, 
                                     outcome_df, 
                                     outcome_category_df, 
                                     outcome_cols, 
                                     outcome_categories, 
                                     factor_cols, 
                                     factor_categories, 
                                     write_csv=True)
    
    
    
    
    # ---------------------------
    # get descriptive info about factors
    # ---------------------------
    fcat_sum_df = factor_category_df.with_columns(pl.sum_horizontal(pl.all()).alias("sum"))
    mean_fcat_per_study = fcat_sum_df["sum"].mean()
    median_fcat_per_study = fcat_sum_df["sum"].median()
    
    
    # ---------------------------
    # get descriptive info about outcomes
    # ---------------------------
    outcat_sum_df = outcome_category_df.with_columns(pl.sum_horizontal(pl.all()).alias("sum"))
    mean_outcat_per_study = outcat_sum_df["sum"].mean()
    median_outcat_per_study = outcat_sum_df["sum"].median()
    
    
    # ---------------------------
    # add sample size to category dfs
    # ---------------------------
    n_col  = df2.select("psychosis_sample_size")
    fcat_sum_df = fcat_sum_df.select("sum")
    df3 = pl.concat([n_col, fcat_sum_df], how = "horizontal")
    df3 = df3.rename({"sum":"n_categories"})
    df3.write_csv("output/study_sample_size_n_fcats.csv")
    
    outcat_sum_df = outcat_sum_df.select("sum")
    df4 = pl.concat([n_col, outcat_sum_df], how = "horizontal")
    df4 = df4.rename({"sum":"n_categories"})
    df4.write_csv("output/study_sample_size_n_outcats.csv")
    
    
    
    # ---------------------------
    # get descriptive info about categories 
    # ---------------------------
    res = em.get_category_descriptors(outcome_category_df, res, category = "outcomes")
    res = em.get_category_descriptors(factor_category_df, res, category = "factors")
    Path("result").mkdir(parents=True, exist_ok=True)
    result = res.write("result/summary.txt")
    
    
    # ---------------------------
    # get frequencies from Result container
    # ---------------------------
    em.get_frequency_dfs_from_result(res, write_csv = True)
    
    
    # ---------------------------
    # get values for use in manuscript
    # ---------------------------
    manuscript_values = em.get_manuscript_values(df2,
                                                 factor_category_df, 
                                                 outcome_category_df, 
                                                 factor_study_counts, 
                                                 outcome_study_counts,
                                                 write_csv = True)


    # ---------------------------
    # get priortitisation descriptives
    # ---------------------------
    em.get_prioritisation_descriptives("data/prioritisation_data.csv", write_csv = True)
    
    
    # ---------------------------
    # save aggregated values for heatmaps
    # ---------------------------
    em.get_dfs_for_heatmap(df_years, 
                           outcome_category_df, 
                           factor_category_df, 
                           write_csv = True)

    # ---------------------------
    # create all plots
    # ---------------------------
    draw_main(save_all_plots = True)



if __name__ == "__main__":

    main(path = "data/All coding for Data for EM Visualiser.json")


