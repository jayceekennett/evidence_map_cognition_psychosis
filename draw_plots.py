#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  6 10:39:12 2026

@author: jayceekennett
"""

import polars as pl
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatter

  

# --------------------------- PRIORITISATION BAR ------------------------------
def prioritisation_results_bar_with_sd(df: pl.DataFrame,
                                       save_plot: bool):
    colours = [
        "lightsalmon",
        "teal",
        "lightblue"]

    impdata = df.select([
        "Inflammation Importance",
        "Physical health Importance",
        "Substance use Importance"])

    rdata = df.select([
        "Inflammation Ranking",
        "Physical health Ranking",
        "Substance use Ranking"])

    # Means and SDs
    impmeans = [impdata[col].mean() for col in impdata.columns]
    impsds = [impdata[col].std() for col in impdata.columns]

    rmeans = [rdata[col].mean() for col in rdata.columns]
    rsds = [rdata[col].std() for col in rdata.columns]

    imp_custom_names = [
        "Inflammation importance",
        "Physical health importance",
        "Substance use importance"]

    r_custom_names = [
        "Inflammation priority",
        "Physical health priority",
        "Substance use priority"]

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    plt.ylim([0, 5])
    bars1 = ax[0].bar(
        imp_custom_names,
        impmeans,
        yerr=impsds,
        capsize=5)

    for bar, colour in zip(bars1, colours):
        bar.set_facecolor(colour)

    ax[0].set_ylabel("Score")
    ax[0].tick_params(axis="x", rotation=45)

    bars2 = ax[1].bar(
        r_custom_names,
        rmeans,
        yerr=rsds,
        capsize=5)

    for bar, colour in zip(bars2, colours):
        bar.set_facecolor(colour)
        
    ax[1].set_ylabel("Score")
    ax[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/prioritisation_results.png", dpi = 300)
    
    
    
    
# --------------------------- STUDIES PER FACTOR BAR-H ------------------------
def studies_per_factor_barh(df: pl.DataFrame,
                            save_plot: bool):
    fig, ax = plt.subplots()
    
    ax.barh(df["factor"], df["n_studies"], color="cornflowerblue")
    ax.set_xlabel("Number of Studies")
    ax.set_ylabel("Factor category")
    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/studies_per_factor_category.png", dpi = 300)
    plt.close(fig)

# --------------------------- STUDIES PER OUTCOME BAR-H -----------------------
def studies_per_outcome_barh(df: pl.DataFrame, 
                             save_plot: bool):
    
    df = df.rename(dict(zip(df.columns, ["outcome", "n_studies"])))
    
    fig, ax = plt.subplots()
    
    ax.barh(df["outcome"], df["n_studies"], color = "lightcoral")
    ax.set_xlabel("Number of Studies")
    ax.set_ylabel("Outcome category")
    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/studies_per_outcome_category.png", dpi = 300)
    plt.close(fig)

# --------------------------- PUBS PER YEAR DOUBLE BAR ------------------------
def pubs_per_year_double_bar(df: pl.DataFrame,
                             save_plot: bool):
    
    df = get_cumulative_years(df)
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))        
    
    ax[0].bar(df["year"], df["n"], color="cornflowerblue")    
    ax[0].set_xlabel("Year")
    ax[0].set_ylabel("Number of publications")
    
    ax[1].bar(df["year"], df["cumulative_n"], color="lightsalmon")
    ax[1].set_xlabel("Year")
    ax[1].set_ylabel("Number of cumulative publications")  
    if save_plot:
        plt.savefig("plots/pubs_per_year_double.png", dpi = 300)
    plt.close(fig)


    
# --------------------------- SAMPLE SIZE BARH --------------------------------
def sample_size_barh(sample_size_categories: pl.DataFrame, 
                    factors: list[str], 
                    outcomes: list[str],
                    save_plot: bool):
    
    fdf = sample_size_categories.filter(pl.col("category").is_in(factors))
    fdf = fdf.sort("n_total")
    odf = sample_size_categories.filter(pl.col("category").is_in(outcomes))
    odf = odf.sort("n_total")
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))  
    
    ax[0].barh(fdf["category"], fdf["n_total"],color = "cornflowerblue")
    ax[0].set_xlabel("Factor")
    ax[0].set_ylabel("Number of participants")
    
    ax[1].barh(odf["category"], odf["n_total"], color= "teal")
    ax[1].set_xlabel("Outcome")
    ax[1].set_ylabel("Number of participants")
    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/n_per_category.png", dpi = 300)
    plt.close(fig)
    
# --------------------------- CATEGORIES HEATMAP ------------------------------
def fcat_heatmap(df: pl.Dataframe, 
                 colour: str, 
                 save_plot: bool = False):
    y_labels = df["factor_type"].to_list()
    x_labels = df.columns[1:]

    values = df.select(x_labels).to_numpy()

    # mask zeros because LogNorm cannot represent 0
    masked_values = np.ma.masked_where(values == 0, values)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    im = ax.imshow(
        masked_values,
        aspect="auto",
        cmap=colour,
        #cmap="RdPu",
        #cmap="OrRd",
        norm=LogNorm(
            vmin=1,
            vmax=values.max()))

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(
        x_labels,
        rotation=45,
        ha="right")

    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)

    ax.set_xlabel("Cognitive outcome")
    ax.set_ylabel("Factor type")

    ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
    ax.grid(which="minor", linewidth=0.5)

    ax.tick_params(which="minor",bottom=False,left=False)

    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]

            ax.text(col, row, str(value), ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, format=LogFormatter())
    cbar.set_label("Number of studies")

    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/categories_heatmap.png", dpi = 300)
    plt.show()
    plt.close(fig)

# --------------------------- GET CUMULATIVE YEARS DF -------------------------
def get_cumulative_years(df: pl.DataFrame) -> pl.DataFrame():
    df_ppy = df.sort("year")
    pubs = df_ppy["n"].to_list()
    c_pubs = [0]
    
    for i in range(len(pubs)):
        new = c_pubs[i] + pubs[i]
        c_pubs.append(new)
        
    c_pubs.pop(0)
    c_pubs = pl.DataFrame(c_pubs)
    c_pubs = c_pubs.rename({"column_0" : "cumulative_n"})
    df_ppy = pl.concat([df_ppy, c_pubs], how = "horizontal")
    return df_ppy

# --------------------------- CATEGORIES/TIME HEATMAP --------------------
def time_heatmap(df: pl.Dataframe, 
                 factors: bool, 
                 save_plot: bool = False):
    
    df = df.sort("year")
    
    if factors:
        xlab = "Factor category"
        colour = "YlOrRd"
        path = "plots/factor_category_heatmap.png"
    else:
        xlab = "Cognitive Outcomes"
        colour = "YlGnBu"
        path = "plots/outcome_category_heatmap.png"
   
    ylab = "Year"
    
    y_labels = df["year"].to_list()
    x_labels = df.columns[1:]

    values = df.select(x_labels).to_numpy()

    # Mask zeros because LogNorm cannot represent 0
    masked_values = np.ma.masked_where(values == 0, values)
    
    fig, ax = plt.subplots(figsize=(16, 10))
    im = ax.imshow(
        masked_values,
        aspect="auto",
        cmap=colour,
        #cmap="RdPu",
        #cmap="OrRd",
        norm=LogNorm(
            vmin=1,
            vmax=values.max()))

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(
        x_labels,
        rotation=45,
        ha="right")

    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels)

    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
    ax.grid(which="minor", linewidth=0.5)

    ax.tick_params(which="minor",bottom=False,left=False)

    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]

            ax.text(col, row, str(value), ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, format=LogFormatter())
    cbar.set_label("Number of studies")

    
    plt.tight_layout()
    if save_plot:
       plt.savefig(path, dpi = 300)
    plt.close(fig)
    

# --------------------------- CATEGORIES DOUBLE BARH --------------------------
def studies_per_cat_barh(df_factors: pl.DataFrame, 
                             df_outcomes: pl.DataFrame,
                             save_plot: bool = False):
    
    df_factors = df_factors.sort("n_studies")
    df_outcomes = df_outcomes.sort("n_studies")
    
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))        
        
    ax[0].barh(df_factors["factor"], df_factors["n_studies"], color="forestgreen")    
    ax[0].set_xlabel("Number of studies")
    ax[0].set_ylabel("Factor categories")
        
    ax[1].barh(df_outcomes["outcome"], df_outcomes["n_studies"], color="teal")
    ax[1].set_xlabel("Number of studies")
    ax[1].set_ylabel("Cognitive outcome categories")  
    plt.tight_layout()
    if save_plot:
        plt.savefig("plots/frequencies_double.png", dpi = 300)



# --------------------------- MAIN --------------------------------------------

def draw_main(save_all_plots: bool = True) -> None:
    # --------------------------- 
    # load data
    # ---------------------------
    df_prioritisation_results = pl.read_csv("data/prioritisation_results.csv")
    df_pdata = pl.read_csv("data/prioritisation_data.csv")
    df_factors = pl.read_csv("output/n_studies_per_factor_category.csv")
    df_outcomes = pl.read_csv("output/n_studies_per_outcome_category.csv")
    mx_cat_f_cat_co = pl.read_csv("output/category_matrix.csv")
    df_ppy = pl.read_csv("output/pubs_per_year.csv")
    df_factyear = pl.read_csv("output/factor_categories_agg_by_year.csv")
    df_outyear = pl.read_csv("output/outcome_categories_agg_by_year.csv")
    sample_size_categories = pl.read_csv("output/sample_size_categories.csv")
    
    
    
    factors = df_factors["factor"].to_list()
    outcomes = df_outcomes["outcome"].to_list()
    
    
    
    # --------------------------- 
    # draw
    # ---------------------------
    Path("plots").mkdir(parents=True, exist_ok=True)
    
    studies_per_factor_barh(df_factors, save_plot = save_all_plots)
    studies_per_outcome_barh(df_outcomes, save_plot = save_all_plots)
    pubs_per_year_double_bar(df_ppy, save_plot = save_all_plots)
    sample_size_barh(sample_size_categories, factors, outcomes, save_plot = save_all_plots)
    fcat_heatmap(mx_cat_f_cat_co, "OrRd", save_plot = save_all_plots)
    time_heatmap(df_factyear, factors = True, save_plot=save_all_plots)
    time_heatmap(df_outyear, factors = False, save_plot = True)
    prioritisation_results_bar_with_sd(df_pdata, save_plot = save_all_plots)
    studies_per_cat_barh(df_factors, df_outcomes, save_plot=save_all_plots)




