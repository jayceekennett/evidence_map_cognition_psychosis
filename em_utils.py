#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jayceekennett
"""

# analysis3.py
from pathlib import Path
import statistics as stats
from collections import Counter
import unicodedata
from typing import Any
from collections.abc import Mapping
import matplotlib.pyplot as plt
import polars as pl
from polars.exceptions import InvalidOperationError
from scipy import stats as sci_stats
from em_classes import Study
import statistics as stats

'''
Helper functions for cleaning the evidence map raw data and creating
csv outputs and populating the Result container

'''

# =============================================================================
# SPLIT SHORT TITLE
# =============================================================================
def split_title(colname: str, df: pl.DataFrame) -> pl.DataFrame:
    """Split a column of the form 'Author (year)' into author and year."""

    pattern = r"^\s*(.*?)\s*\(([^()]*)\)[a-zA-Z]?\s*$"    

    return df.with_columns(
        [
            pl.col(colname).str.extract(pattern, 1).alias("author"),
            pl.col(colname).str.extract(pattern, 2).alias("year"),
        ]
    )


# =============================================================================
# FORMAT DF
# =============================================================================
def clean_df(df: pl.DataFrame) -> pl.DataFrame:
    """
    solves formatting issues where 1-50 was changed during csv transformation
    strip.() all colnames and ensure unicode standardisation
    adds row index
    """

    df = df.with_columns(pl.col("n_psychosis").replace("Jan-50", "1-50"))
    df = df.with_row_index()
    df = split_title("short_title", df)
    
    new_columns = [col.strip() for col in df.columns]
    out = []
    for nc in new_columns:
        TRANSLATION = str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201B": "'",
        "\u02BC": "'",
        "\u2032": "'",
        "\u0060": "'",
        "\u00B4": "'",
    })
        s = nc.translate(TRANSLATION)
        out.append(s)
        
    # fix EPPI export issues:

    df[321, 1]  = "Duan (2025)"
    df[389, 1]  = "Fond (2018)d"
    df[633, 1]  = "Kanchanatawan (2019)d"
    df[755, 1]  = "Li (2023)d"
    df[1002, 1] = "Slot (2025)"
    
    normalised_columns = [unicodedata.normalize("NFC", col) for col in out]
    out = df.rename(dict(zip(df.columns, normalised_columns)))
    
    return out

# =============================================================================
# CLEAN LIST OF STRINGS
# =============================================================================
def clean_list(lst: list[str]) -> list[str]:
    """Standardise list of str with existing data strs"""
    
    new_lst = [name.strip() for name in lst]
    out = []
    for nc in new_lst:
        TRANSLATION = str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201B": "'",
        "\u02BC": "'",
        "\u2032": "'",
        "\u0060": "'",
        "\u00B4": "'",
    })
        s = nc.translate(TRANSLATION)
        out.append(s)
    
    normalised_names = [unicodedata.normalize("NFC", name) for name in out]

    return normalised_names


# =============================================================================
# RESULT
# =============================================================================
class Result:
    def __init__(self):
        """
        container for accessible storage of key descriptive information
        about the map designed to be written to txt format
        """
                
        self.n_factors = None
        self.n_outcomes = None
        self.n_studies = None
        self.factor_list = []
        self.outcome_list = []
        self.study_type_freq = []
        self.sample_size_freq = []
        self.conditions_freq = []
        self.controls_freq = []
        self.year_range = ()
        self.n_studies_by_factor_category = []
        self.n_studies_by_outcome_category = []
        self.outcome_category_stats = {}
        self.factor_category_stats = {}

        
    def write(self, path: str | Path):
        
        results = ["LSR5 Evidence Map\n"]
        results.append(f"\n{self.n_studies} studies included \n")
        results.append(f"\n-Number of factors studied: {self.n_factors}\n")
        results.append(f"\n-Number of outcomes studied: {self.n_outcomes}\n")
        results.append(f"\n-Range of publication years: {self.year_range}\n")
        results.append("\n-Number of studies measuring each factor category:\n")
        
        for pair in self.n_studies_by_factor_category:
            cat, n = pair
            results.append(f"{cat}: {n}")
            
        results.append("\n-Number of studies measuring each outcome category:\n")
        for pair in self.n_studies_by_outcome_category:
            cat, n = pair
            results.append(f"{cat}: {n}")
            
        results.append(f"-Mean number of factors measured by each study: {self.factor_category_stats['mean']}\n")
        results.append(f"-Median number of factors measured by each study: {self.factor_category_stats['median']}\n")
        results.append(f"-Range of number of factors measured by each study: {self.factor_category_stats['range'][0]} to {self.factor_category_stats['range'][1]}\n\n")
        
        results.append(f"-Mean number of outcomes measured by each study: {self.outcome_category_stats['mean']}\n")
        results.append(f"-Median number of outcomes measured by each study: {self.outcome_category_stats['median']}\n")
        results.append(f"-Range of number of outcomes measured by each study: {self.outcome_category_stats['range'][0]} to {self.outcome_category_stats['range'][1]}\n")
        
        results_str = "\n".join(results)
        
        filepath = Path(path)
        filepath.write_text(results_str, encoding = "utf-8")
        
        return results_str

# =============================================================================
# PATH TO NESTED DICT
# =============================================================================
def paths_to_nested_dict(
    paths: list[str],
    separator: str = "\\") -> dict[str, Any]:
    """Convert hierarchical path strings into nested dictionaries."""

    result: dict[str, Any] = {}

    for path in paths:
        parts = path.split(separator)
        current_level = result

        for part in parts:
            part = part.strip()
            current_level = current_level.setdefault(part, {})

    return result

# =============================================================================
# GET NESTED DICTS
# =============================================================================
def get_nested_dicts(dct: dict[str, [dict]]) -> dict[str, Any]:
    """apply paths_to_nested_dict() to the keys of a dict"""
    
    mstr = {}
    for k, v in dct.items():
        nst = paths_to_nested_dict(v.keys())
        mstr[k]  = nst
    return mstr

# =============================================================================
# GET DESCENDANTS
# =============================================================================
def get_descendants(tree: dict[str, Any], key: str) -> list[str]:
    """
    Return every key contained beneath a specified key in a nested dict
    """

    def descendants(d: dict[str, Any]) -> list[str]:
        keys = []

        for k, v in d.items():
            keys.append(k)
            if isinstance(v, dict):
                keys.extend(descendants(v))

        return keys

    def search(d: dict[str, Any]) -> list[str] | None:
        if key in d:
            value = d[key]
            if isinstance(value, dict):
                return descendants(value)
            return []

        for value in d.values():
            if isinstance(value, dict):
                result = search(value)
                if result is not None:
                    return result

        return None

    result = search(tree)

    if result is None:
        raise KeyError(f"Key '{key}' not found.")
        
    unique_res = []
    for res in result:
        if res not in unique_res:
            unique_res.append(res)
    
    out = []
    for ur in unique_res:
        TRANSLATION = str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201B": "'",
        "\u02BC": "'",
        "\u2032": "'",
        "\u0060": "'",
        "\u00B4": "'",
    })
        s = ur.translate(TRANSLATION)
        out.append(s)
    return out


# =============================================================================
# FILTER DF FOR FACTORS AND OUTCOMES
# =============================================================================
def get_lists(df: pl.Dataframe, res: Result, master: dict[str, Any]) -> Result:
    """
    filter a pl.DataFrame seperately for factors and outcomes and add lists
    of all factors and outomes to Result and number of outcomes/factors
    """
    
    factors_cols = get_descendants(master, "Factors")
    factors_cols.pop(0)
    df_factors = df.select(factors_cols)
    dft = df_factors.transpose(include_header=True)
    res.factor_list = dft["column"].to_list()
    res.n_factors = len(res.factor_list)
    
    outcome_cols = get_descendants(master, "Cognitive Outcomes")
    outcome_cols.pop(0)
    df_outcomes = df.select(outcome_cols)
    doft = df_outcomes.transpose(include_header=True)
    res.outcome_list = doft["column"].to_list()
    res.n_outcomes = len(res.outcome_list)
    
    return res

# =============================================================================
# GET METHODS FREQUENCIES
# =============================================================================
def get_methods_frequencies(df: pl.DataFrame, res: Result) -> Result:
    """
    populate Result with descriptive information on the methods used
    by studies in the map
    """
    
    methods = df["methodology"].to_list()
    methodology = []
    for m in methods:
        if m is None:
            continue
        msplt = m.split(sep=",")
        methodology.extend(msplt)
        
    res.study_type_freq = Counter(methodology).most_common()
    
    
    condition = df["conditions"].to_list()
    conditions = []
    for c in condition:
        if c is None:
            continue
        csplt = c.split(sep=",")
        conditions.extend(csplt)
        
    res.conditions_freq = Counter(conditions).most_common()
    
    n_psychosis = df["n_psychosis"].to_list()
    res.sample_size_freq = Counter(n_psychosis).most_common()
    
    
    controls = df["controls"].to_list()
    control_conditions = []
    for c in controls:
        if c is None:
            continue

        csplt = c.split(sep=",")
        control_conditions.extend(csplt)
            
    res.controls_freq = Counter(control_conditions).most_common()
    
    return res

# =============================================================================
# GET PUBLICATION YEAR RANGE
# =============================================================================
def get_range(df: pl.DataFrame):
    """returns a pl.DataFrame containing min and max years in df"""
    
    year = df.select(pl.col("year"))
    year = year.with_columns(pl.col("year")
                             .cast(pl.Float32(), strict = False))
    return (year["year"].min(), year["year"].max())



# ---------------------------  GET DESCENDANTS DF -----------------------------

# =============================================================================
# CREATE DESCENDANTS DF
# =============================================================================
def create_descendants_df(df: pl.DataFrame, 
                          master: dict[str, Any], 
                          key:str) -> pl.DataFrame:
    """
    Create a df by filtering for columns returned by get_descendents()
    year is added as an additional column by default
    """
    
    colnames = get_descendants(master, key)
    colnames.pop(0)
    colnames.append("year")
    selected = df.select(colnames)
    numeric = selected.with_columns(pl.all().cast(pl.Int32(), strict = False))
    
    return numeric


# --------------------------- GET CUSTOM FREQUENCIES --------------------------
def get_frequency_multiple_codes(df: pl.DataFrame, 
                                 colnames: list[str], 
                                 filter_by: str = None) -> dict[str, int]:
    """
    Returns a dict of {name: frequency} of certain codes (given as colnames).
    filter_by can be used to filter the frequencies by an additional code
    e.g. frequencies of [x, y, x] that are also associated with 'filter_by'
    """
    
    if filter_by is None:
        return None
        
    df1 = df.filter(pl.col(filter_by).is_not_nan())
    
    selected = df1.select(colnames)
    counts = {}
    for col in selected.columns:
        try:
            counts[col] = selected[col].sum()
        except InvalidOperationError:
            continue
    return counts



# =============================================================================
# GET BASE CODE PATHS
# =============================================================================
def get_base_code_paths(tree: Mapping, 
                        path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Return the full path to every base code."""
   
    paths = []
    for key, value in tree.items():
        current = path + (key,)

        if not isinstance(value, Mapping):
            continue

        if not value:
            paths.append(current)
        else:
            paths.extend(get_base_code_paths(value, current))

    return paths

# =============================================================================
# GET BASE CODES ONLY
# =============================================================================
def get_base_codes(tree: Mapping) -> list[str]:
    """Return all keys whose value is an empty dictionary."""
    
    base_codes = []
    for key, value in tree.items():
        if not isinstance(value, Mapping):
            continue

        if not value:
            base_codes.append(key)
        else:
            base_codes.extend(get_base_codes(value))

    return base_codes



# =============================================================================
# EXTRACT SPECIFIED DATA
# =============================================================================
def get_search_df(df: pl.DataFrame, 
                  specified_cols: list[str]) -> pl.DataFrame:
    """
    takes pl.DataFrame and filters for specified cols while retaining
    study characteristics info
    """
    
    # add study info cols to list
    default_cols = ["index", "short_title", "methodology", "author", "year"]
    default_cols.extend(specified_cols)
    
    # select cols
    df1 = df.select(default_cols)
    
    # change specified cols to numeric
    df2 = df1.with_columns([pl.col(col).cast(pl.Int32)for col in specified_cols])
    
    df2 = df2.with_columns(pl.col("index").cast(pl.Int32))
    
    # fill null with 0
    df3 = df2.with_columns([pl.col(col).fill_null(0) for col in specified_cols])
    
    return df3


# =============================================================================
# SEARCH FOR SINGLE CODE
# =============================================================================
def single_code_search(df: pl.DataFrame, 
                       specified_cols: list[str], 
                       search_term: str) -> pl.DataFrame:
    search_df = get_search_df(df, specified_cols)
    """
    Returns a df of study information and all studies which only reported one factor/outcome
    (search term). Specified cols must be factor cols or outcome cols
    """
    
    if search_term not in search_df.columns:
        print(f"WARNING: {search_term} not found in search df")
        return None
    
    study_info = search_df.select(["index", "short_title", "methodology", "author", "year"])
    
    search_df1 = search_df.drop(["short_title", "methodology", "author", "year"])

    # get a df of all studies which selected were coded with search_term
    search_df2 = search_df1.filter(pl.col(search_term) == 1)

    search_df3 = search_df2.with_columns(pl.sum_horizontal(pl.col(specified_cols).alias("sum")))
    search_df4 = search_df3.filter(pl.col("sum") == 1)
    if search_df4.height == 0:
        print(f"No studies contain the only factor/outcome {search_term}")
        return None
    
    search_df5 = search_df4.join(study_info, on="index", how = "inner")
    return search_df5

# =============================================================================
# GET CATEGORIES
# =============================================================================
def get_categories(master: dict[str, dict],
                   df: pl.DataFrame
                   ) -> tuple[dict[str, list], dict[str, list]]:
    """
    returns dicts of factor and outcome categories from the nested master
    nested dict
    """
# create factor type categories
    factor_categories = {}
    for var in master.values():
        for k, v in var.items():
            if k == "Study and Sample":
                pass
            elif k == "Cognitive Outcomes":
                pass
            else:
                for key in v.keys():
                    descendants = get_descendants(master, key)
                  #  category_list.pop(0)
                
                    factor_categories[key] = [
                    col for col in descendants
                    if col in df.columns
                ]
                    
     # create outcome type categories               
    outcome_categories = {}
    for var in master.values():
        for k, v in var.items():
            if k == "Study and Sample":
                pass
            elif k == "Factors":
                pass
            else:
                for key in v.keys():
                    descendants= get_descendants(master, key)
                    #category_list.pop(0)
                
                    outcome_categories[key] = [
                    col for col in descendants
                    if col in df.columns
                ]
    return factor_categories, outcome_categories


# =============================================================================
# GET DFS FOR COUNTING
# =============================================================================
def get_dfs_for_counting(df_for_crosstab: pl.DataFrame,
                         factor_cols: list[str],
                         outcome_cols: list[str],
                         factor_categories: dict[str, Any],
                         outcome_categories: dict[str, Any],
                         ) -> tuple[pl.DataFrame, 
                                    pl.DataFrame, 
                                    pl.DataFrame,
                                    pl.DataFrame]:
    
    """
    take pl.DataFrame, identify cols that include factors, factor
    categories, outcomes, outcome categories, cast cols to pl.UInt32
    and fill null/NaN with 0
    """
    
    # y = all studies, x = factors
    factor_df = df_for_crosstab.select(
        pl.col(factor_cols)
        .fill_null(0)
        .fill_nan(0)
        .cast(pl.UInt32)
    )
    
    factor_category_df = factor_df.select(factor_categories.keys())

    # y = all studies, x = outcomes
    outcome_df = df_for_crosstab.select(
        pl.col(outcome_cols)
        .fill_null(0)
        .fill_nan(0)
        .cast(pl.UInt32)
    )

    outcome_category_df = outcome_df.select(outcome_categories.keys())
    
    return factor_df, factor_category_df, outcome_df, outcome_category_df


# =============================================================================
# GET MATRICES
# =============================================================================
def get_matrices(factor_df: pl.DataFrame,
                 factor_category_df: pl.DataFrame,
                 outcome_df: pl.DataFrame,
                 outcome_category_df: pl.DataFrame,
                 outcome_cols: list[str],
                 outcome_categories: dict[str, Any],
                 factor_cols: list[str],
                 factor_categories: dict[Any],
                 save_csv: bool = False
                 ) -> tuple[pl.DataFrame, 
                            pl.DataFrame, 
                            pl.DataFrame,
                            pl.DataFrame]:
    """
    takes dfs where factor/outcome present = 1, else 0
    changes all dfs to numpy matrices and then back to pl.DataFrame
    Returns:
        mx_cat_f_all_co: y = factor categories, x = all outcomes
        mx_all_f_all_co: y = all factors, x = all outcomes
        mx_all_f_cat_co: y = all factors, x = outcome categories
        mx_cat_f_cat_co: y = outcome categories, x = factor categories
    optional save to csv argument
    """
    factor_mx = factor_df.to_numpy()
    factor_category_mx = factor_category_df.to_numpy()
    outcome_mx = outcome_df.to_numpy()
    outcome_category_mx = outcome_category_df.to_numpy()
    
    # create matrices
    factor_type_outcome_counts = factor_category_mx.T @ outcome_mx
    factor_outcome_counts = factor_mx.T @ outcome_mx
    factor_outcome_type_counts = factor_mx.T @ outcome_category_mx
    factor_type_outcome_type_counts = factor_category_mx.T @ outcome_category_mx
    
    # y = factor categories, x = all outcomes
    mx_cat_f_all_co = (
        pl.DataFrame(
            factor_type_outcome_counts,
            schema=outcome_cols,
            orient="row")
        .insert_column(
            0,
            pl.Series("factor_type", list(factor_categories))))
    
    # y = all factors, x = all outcomes
    mx_all_f_all_co = (
        pl.DataFrame(
            factor_outcome_counts,
            schema=outcome_cols,
            orient="row")
        .insert_column(
            0,
            pl.Series("factor_type", factor_cols)))

    # y = all factors, x = outcome categories
    mx_all_f_cat_co = (
        pl.DataFrame(
            factor_outcome_type_counts,
            schema=list(outcome_categories),
            orient="row")
        .insert_column(
            0,
            pl.Series("factor_type", factor_cols)))
    
    mx_cat_f_cat_co = (
        pl.DataFrame(
            factor_type_outcome_type_counts,
            schema=list(outcome_categories),
            orient="row")
        .insert_column(
            0,
            pl.Series("factor_type", list(factor_categories)),
        ))
    if save_csv:
        mx_cat_f_all_co.write_csv("crosstab_by_factor_type.csv")
        mx_all_f_all_co.write_csv("crosstab_all.csv")
        mx_all_f_cat_co.write_csv("crosstab_by_outcome_type.csv")
        mx_cat_f_cat_co.write_csv("crosstab_by_all_types.csv")
        
    return mx_all_f_all_co, mx_cat_f_all_co, mx_all_f_cat_co, mx_cat_f_cat_co


# =============================================================================
# GET COUNTS
# =============================================================================
def get_study_counts(factor_df: pl.DataFrame,
                     factor_category_df: pl.DataFrame,
                     outcome_df: pl.DataFrame,
                     outcome_category_df: pl.DataFrame,
                     outcome_cols: list[str],
                     outcome_categories: dict[str, Any],
                     factor_cols: list[str],
                     factor_categories: dict[str, Any]
                     )  -> tuple[pl.DataFrame, 
                                pl.DataFrame, 
                                pl.DataFrame,
                                pl.DataFrame]:
    """
    Uses crosstab dfs to count number of studies per factor/outcome
    Returns:
        factor_study_counts:        n studies per factor category
        all_factor_study_counts:    n studies per factor
        outcome_study_counts:       n studies per outcome category
        all_outcome_study_counts:   n studies per outcome
 
    """
    factor_study_counts = (
        factor_category_df.select(
            pl.col(factor_categories.keys())
            .fill_null(0)
            .fill_nan(0)
            .cast(pl.UInt8)
            .sum()
        )
        .unpivot(
            variable_name="factor",
            value_name="n_studies",
        ))
    
    all_factor_study_counts = (
        factor_df.select(
            pl.col(factor_cols)
            .fill_null(0)
            .fill_nan(0)
            .cast(pl.UInt8)
            .sum()
        )
        .unpivot(
            variable_name="factor",
            value_name="n_studies",
        ))
    
    outcome_study_counts = (
        outcome_category_df.select(
            pl.col(outcome_categories.keys())
            .fill_null(0)
            .fill_nan(0)
            .cast(pl.UInt8)
            .sum()
        )
        .unpivot(
            variable_name="outcome",
            value_name="n_studies",
        ))
    all_outcome_study_counts = (
        outcome_df.select(
            pl.col(outcome_cols)
            .fill_null(0)
            .fill_nan(0)
            .cast(pl.UInt8)
            .sum()
        )
        .unpivot(
            variable_name="outcome",
            value_name="n_studies",
        ))
    
    return factor_study_counts, all_factor_study_counts, outcome_study_counts, all_outcome_study_counts

# =============================================================================
# SHOW FACTOR TREE
# =============================================================================
def show_factor_tree(master: dict[str, [Any]]) -> None:
    """prints all factors"""
    
    fx = master["Factors"]["Factors"]
    for k, v in fx.items():
        print(f"Factor: {k}")
        for var in v:
            print(f"-{var}")
            
# =============================================================================
# SHOW OUTCOME TREE
# =============================================================================
def show_outcome_tree(master: dict[str, [Any]]) -> None:
    """prints all outcomes"""
    cx = master["Cognitive Outcomes"]["Cognitive Outcomes"]
    for k, v in cx.items():
        print(f"Outcome: {k}")
        for var in v:
            print(f"-{var}")

# =============================================================================
# SHOW N FACTOR SUBCODES
# =============================================================================
def show_number_of_factor_subcodes(master: dict[str, [Any]]) -> None:
    """print number of factor subcodes"""
    
    fx = master["Factors"]["Factors"]
    n_subcats = {}   
    for k in fx.keys():
        n = get_descendants(master, k)
        n_subcats[k] = n
    
    for k, v in n_subcats.items():
        print(f"{k}: {len(v)}")

# =============================================================================
# SHOW N OUTCOME SUBCODE
# =============================================================================
def show_number_of_outcome_subcodes(master: dict[str, [Any]]) -> None:
    """print number of outcome subcodes"""
    
    cx = master["Cognitive Outcomes"]["Cognitive Outcomes"]
    n_subcats = {}   
    for k in cx.keys():
        n = get_descendants(master, k)
        n_subcats[k] = n
    
    for k, v in n_subcats.items():
        print(f"{k}: {len(v)}")

# =============================================================================
# SHOW SHAPIRO RESULTS
# =============================================================================
def show_shapiro(factor_study_counts: pl.DataFrame, 
                 outcome_study_counts: pl.DataFrame) -> None:
    """
    print results of a Shapiro test for normality for distribution
    of factors and outcomes
    """
    
    var = factor_study_counts["n_studies"].to_list()
    print("FACTORS:")
    print(sci_stats.describe(var))
    print(sci_stats.shapiro(var))
    print(f"Median: {stats.median(var)}")
    
    var1 = outcome_study_counts["n_studies"].to_list()
    print("OUTCOMES:")
    print(sci_stats.describe(var1))
    print(sci_stats.shapiro(var1))
    print(f"Median: {stats.median(var1)}")
    

# =============================================================================
# GET COUNTS
# =============================================================================
def get_counts(df: pl.DataFrame, 
               outcat_names: list[str], 
               fcat_names: list[str]) -> tuple[dict, dict]:
    """
    Return dict of the number of studies per factor/outcome category using category names
    """    

    default = ["short_title", "index", "year"]
    to_select = default.copy()
    to_select.extend(fcat_names)
    
    factors = df.select(to_select)
    factors = factors.with_columns(pl.col(fcat_names).cast(pl.Int32()).fill_nan(0).fill_null(0))
    
    factor_counts = {}
    for col in factors.columns:
        if col in fcat_names:
            factor_counts[col] = factors[col].sum()
        
    to_select = default.copy()
    to_select.extend(outcat_names)
    outcomes= df.select(to_select)
    
    outcomes = outcomes.with_columns(pl.col(outcat_names).cast(pl.Int32()).fill_nan(0).fill_null(0))
    outcome_counts = {}
    for col in outcomes.columns:
        if col in outcat_names:
            outcome_counts[col] = outcomes[col].sum()
            
    return factor_counts, outcome_counts

# =============================================================================
# GET CATEGORY DESCRIPTORS
# ============================================================================
def get_category_descriptors(category_df: pl.DataFrame,
                              res: Result,
                              category: str) -> tuple[int, int]:
    """
    adds the following info to Result for factor/outcome categories:
        mean categories measured across all studies
        median categories measured across all studies
        range of categories measured across all studies
    """

    range_df = category_df.with_columns(
        pl.sum_horizontal(pl.all()).alias("sum"))
    
    range_col = range_df["sum"].to_list()
    range_n = (min(range_col), max(range_col))
    
    mean_n =  stats.mean(range_col)
    
    median_n = stats.median(range_col)
    
    if category == "factors":
        res.factor_category_stats["mean"] = round(mean_n, 0)
        res.factor_category_stats["median"] = round(median_n, 0)
        res.factor_category_stats["range"] = range_n
    else:
        res.outcome_category_stats["mean"] = round(mean_n)
        res.outcome_category_stats["median"] = round(median_n, 0)
        res.outcome_category_stats["range"] = range_n
    
    return res


# =============================================================================
# GET PUBLICATIONS PER YEAR
# =============================================================================
def get_pubs_per_year(df: pl.DataFrame, 
                      write_csv: bool) -> tuple[pl.Dataframe, pl.DataFrame]:
    """get dataframes for number of publications per year & with years aggregated"""
    
    df =  split_title("short_title", df)
    df_years = df.with_columns((pl.col("year").cast(pl.Int32)))
    df_years_agg = df_years.group_by("year").agg(pl.len().alias("n"))
    if write_csv:
        df_years_agg.write_csv("output/pubs_per_year.csv")
    return df_years, df_years_agg



# =============================================================================
# FILL RESULTS CONTAINER
# =============================================================================
def create_fill_result(df: pl.DataFrame, 
                       master: dict[str, Any],
                       all_studies: list[Study],
                       factor_counts: pl.DataFrame,
                       outcome_counts: pl.DataFrame) ->  Result:
    """
    Initialise results container using main pl.dataframe, 
    dict of code paths,list of Study objects, and pl.dataframes 
    of factor/outcome counts and add descriptive info to Result
    """
    res =  Result()
    res =  get_lists(df, res, master)
    res =  get_methods_frequencies(df, res)
    res.year_range =  get_range(df)
    res.n_studies = len(all_studies)
    
    factor_counts_list = []
    for k, v in factor_counts.items():
        factor_counts_list.append((k, v))
        
    outcome_counts_list = []
    for k, v in outcome_counts.items():
        outcome_counts_list.append((k, v))
    
    res.n_studies_by_factor_category = factor_counts_list
    res.n_studies_by_outcome_category = outcome_counts_list  
    return res



# --------------------------- GET FRQUENCY DFS --------------------------------

# =============================================================================
# GET FREQUENCY DFS
# =============================================================================
def get_frequency_dfs_from_result(res:  Result, 
                                  write_csv: bool
                                  ) -> tuple[pl.DataFrame, pl.DataFrame,
                                             pl.DataFrame, pl.DataFrame]:
    """
    create pl.dataframes for control conditions frequency, methods frequencies,
    psychosis conditions frequency, and sample size frequency.
    Optional write_csv argument
    """
                                                            
    control_df = pl.DataFrame(res.controls_freq, strict = False).transpose()
    control_df = control_df.rename(dict(zip(control_df.columns, ["control_condition", "freq"])))
    
    
    conditions_df = pl.DataFrame(res.conditions_freq, strict = False).transpose()
    conditions_df = conditions_df.rename(dict(zip(conditions_df.columns, ["psychosis condition", "freq"])))
    
    
    methods_df = pl.DataFrame(res.study_type_freq, strict = False).transpose()
    methods_df = methods_df.rename(dict(zip(methods_df.columns, ["study_design", "freq"])))
    
    
    sample_size_df = pl.DataFrame(res.sample_size_freq, strict = False).transpose()
    sample_size_df = sample_size_df.rename(dict(zip(sample_size_df.columns, ["sample_size", "freq"])))
    
    if write_csv:
        Path("output").mkdir(parents=True, exist_ok=True)
        control_df.write_csv("frequencies/control_conditions.csv")
        conditions_df.write_csv("frequencies/psychosis_conditions.csv")
        methods_df.write_csv("frequencies/study_designs.csv")
        sample_size_df.write_csv("frequencies/sample_sizes.csv")
        
    return control_df, conditions_df, methods_df, sample_size_df
            

# =============================================================================
# PREP DFS FOR AGGREGATING
# =============================================================================
# drop cols that are not factors or outcomes
def prep_df_for_aggregating(df: pl.DataFrame, 
                            factor_cols: list[str], 
                            outcome_cols: list[str],
                            factor_categories: dict[str, list[str]],
                            outcome_categories: dict[str, list[str]]) -> pl.DataFrame:
    """
    prepare data for aggregation and crosstab. drop irrelevant columns, change
    to numeric, run a check for missing columns in factor/outcome category lists
    """
    
    cat_cols = factor_cols.copy()
    cat_cols.extend(outcome_cols)
    not_for_crosstab = [col for col in df.columns if col not in cat_cols]
    df_for_crosstab = df.drop(not_for_crosstab)
    
    # change to numeric
    df_for_crosstab = df_for_crosstab.cast(pl.Int32)
    
    
    # test for missing items
    for category, columns in factor_categories.items():
        missing = [col for col in columns if col not in df_for_crosstab.columns]
    
        if missing:
            print(f"{category}:")
            print(f"  Missing columns: {missing}")
            
    for category, columns in outcome_categories.items():
        missing = [col for col in columns if col not in df_for_crosstab.columns]
    
        if missing:
            print(f"{category}:")
            print(f"  Missing columns: {missing}")
    
    return df_for_crosstab




# =============================================================================
# GET PARTICIPANTS PER CATEGORY
# =============================================================================
def get_participants_per_category(df: pl.DataFrame, 
                                  factor_category_df: pl.DataFrame,
                                  outcome_category_df: pl.DataFrame,
                                  write_csv: bool = False) -> pl.DataFrame:
    '''
    calculate participant sample size for every category in a given category df
    (factors or outcomes)
    category_type should be specified as either factor or outcome
    the correct participant size for Kumari (2006) is added with a guard that
    provents overwriting of the wrong study.
    Liu (2007)b is removed as the sample size was unclear
    See notes about Hugunin (2022)
    '''

    # correct extraction inconsistencies

    if df[707, "short_title"] != "Kumari (2006)":
        print("Expecting row 707 to be Kumari (2006) - participant n not changed.")
        pass   
    else:
        df[707, "psychosis_sample_size"] = "25"
    
        # remove study with unclear sample size
        df = df.remove(pl.col("short_title").is_in(["Liu (2007)b"]))
        
        st_n = df.select(pl.col(["short_title", "psychosis_sample_size"]))
        df1 = pl.concat([st_n, factor_category_df, outcome_category_df], how = "horizontal")
        df1 = df1.with_columns(pl.col("psychosis_sample_size").str.strip_chars())

          
        df2 = df1.with_columns(pl.col("psychosis_sample_size").cast(pl.Int32()))
        cats = factor_category_df.columns
        cats.extend(outcome_category_df.columns)
        
        dct = {"category": [],
               "n_total": [],
               "n_min": [],
               "n_max": [],
               "mean": [],
               "median": [],
               "n_q1": [],
               "n_q3": [],
               }
        for cat in cats:
            df3 = df2.filter(pl.col(cat) > 0)
            ns = df3["psychosis_sample_size"].sum()
            dct["category"].append(cat)
            dct["n_total"].append(ns)
            dct["n_min"].append(df3["psychosis_sample_size"].min())
            dct["n_max"].append(df3["psychosis_sample_size"].max())      
            dct["mean"].append(df3["psychosis_sample_size"].mean())
            dct["median"].append(df3["psychosis_sample_size"].median())
            dct["n_q1"].append(df3["psychosis_sample_size"].quantile(0.25))
            dct["n_q3"].append(df3["psychosis_sample_size"].quantile(0.75))
            

        df4 = pl.DataFrame(dct)
        
        if write_csv:
            df4.write_csv(f"output/sample_size_categories.csv")
        
        return df4, df2
 

# =============================================================================
# GET DFS FOR HEATMAP
# =============================================================================
def get_dfs_for_heatmap(df_years: pl.Dataframe,
                        outcome_category_df: pl.DataFrame,
                        factor_category_df: pl.DataFrame,
                        write_csv: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    
    """ 
    Takes the pl.dataframes: df_years, outcome_category_df, and factor_category_df 
    created earlier and creates pl.dataframes of factor/outcome categories 
    aggregated by year. optional write_csv argument
    """
    # ---------------------------
    # get df for outcomes/year heatmap
    # ---------------------------
    all_years = df_years.select("year")
    outyear = pl.concat([all_years, outcome_category_df], how = "horizontal")
    df_outyear_agg = outyear.group_by("year").agg(pl.all().sum())
    
    # ---------------------------
    # get df for factors/year heatmap
    # ---------------------------
    factyear = pl.concat([all_years, factor_category_df], how = "horizontal")
    df_factyear_agg = factyear.group_by("year").agg(pl.all().sum())
    
    if write_csv:
        Path("output").mkdir(parents=True, exist_ok=True)
        df_outyear_agg.write_csv("output/outcome_categories_agg_by_year.csv")
        df_factyear_agg.write_csv("output/factor_categories_agg_by_year.csv")
    
    return df_outyear_agg, df_factyear_agg


# =============================================================================
# GET MATRICES AND STUDY COUNTS
# =============================================================================
def get_matrices_and_study_counts(factor_df: pl.DataFrame,
                                  factor_category_df: pl.DataFrame,
                                  outcome_df: pl.DataFrame,
                                  outcome_category_df: pl.DataFrame,
                                  outcome_cols: list[str],
                                  outcome_categories: dict[str, list[str]],
                                  factor_cols: list[str],
                                  factor_categories: dict[str, list[str]],
                                  write_csv: bool) -> None:
    
    """
    Takes pl.dataframes of categories/factors, lists of all outcomes/factors
    and dictionaries of the factors/outcomes that make up each category and
    creates matrices of their possible combinations.
    """
    

    mx_all_f_all_co, mx_cat_f_all_co, mx_all_f_cat_co, mx_cat_f_cat_co =  get_matrices(
        factor_df,
        factor_category_df,
        outcome_df,
        outcome_category_df,
        outcome_cols,
        outcome_categories,
        factor_cols,
        factor_categories)
    
    
    # ---------------------------
    # get study counts
    # ---------------------------
    factor_study_counts, all_factor_study_counts, outcome_study_counts, all_outcome_study_counts =  get_study_counts(
        factor_df,
        factor_category_df,
        outcome_df,
        outcome_category_df,
        outcome_cols,
        outcome_categories,
        factor_cols,
        factor_categories)

    if write_csv:
        Path("output").mkdir(parents=True, exist_ok=True)
        factor_study_counts.write_csv("output/n_studies_per_factor_category.csv")
        outcome_study_counts.write_csv("output/n_studies_per_outcome_category.csv")   
        all_factor_study_counts.write_csv("output/n_studies_per_factor.csv")
        all_outcome_study_counts.write_csv("output/n_studies_per_outcome.csv")
        mx_all_f_all_co.write_csv("output/subcategory_matrix.csv")
        mx_all_f_cat_co.write_csv("output/outcome_category_matrix.csv")
        mx_cat_f_all_co.write_csv("output/factor_category_matrix.csv")
        mx_cat_f_cat_co.write_csv("output/category_matrix.csv")

# =============================================================================
# GET MANUSCRIPT VALUES
# =============================================================================
def get_manuscript_values(df2: pl.DataFrame,
                          factor_category_df: pl.DataFrame,
                          outcome_category_df: pl.DataFrame,
                          factor_study_counts: pl.DataFrame,
                          outcome_study_counts: pl.DataFrame,
                          write_csv: bool = False) -> pl.DataFrame:
    """
    takes dfs already created and returns a pl.dataframe of descriptive values
    for reporting in the manuscript
    """
    
    dct= {
        "category_type": [],
        "mean_study_per_cat": [],
        "sd_study_per_cat": [],
        "median_study_per_cat": [],
        "min_study_per_cat": [],
        "max_study_per_cat": [],
        "q1_study_per_cat": [],
        "q3_study_per_cat": [],
        "mean_cat_per_study": [],
        "sd_cat_per_study": [],
        "median_cat_per_study": []
        }
    
    n_col  = df2.select("psychosis_sample_size")
    
    if "column_0" in factor_study_counts.columns:
        factor_study_counts = factor_study_counts.rename({"column_0": "n_studies"})
        
    if "column_0" in outcome_study_counts.columns:
        outcome_study_counts = outcome_study_counts.rename({"column_0": "n_studies"})
        
    for df in [factor_study_counts, outcome_study_counts]:
        if "Other Biomarkers" in df["column"]:
            category_type = "factors"
        else:
            category_type = "outcomes"
            
        dct["category_type"].append(category_type)
        dct["mean_study_per_cat"].append(df["n_studies"].mean())
        dct["sd_study_per_cat"].append(df["n_studies"].std())                                 
        dct["median_study_per_cat"].append(df["n_studies"].median())
        dct["min_study_per_cat"].append(df["n_studies"].min())
        dct["max_study_per_cat"].append(df["n_studies"].max())
        dct["q1_study_per_cat"].append(df["n_studies"].quantile(0.25))
        dct["q3_study_per_cat"].append(df["n_studies"].quantile(0.75))
        
    for df in [factor_category_df, outcome_category_df]:
        if "Biomarkers" in df.columns:
            category_type = "fcats"
        else:
            category_type = "outcats"
        
        cat_sum_df = df.with_columns(pl.sum_horizontal(pl.all()).alias("sum"))
        dct["mean_cat_per_study"].append(cat_sum_df["sum"].mean())
        dct["median_cat_per_study"].append(cat_sum_df["sum"].median())
        dct["sd_cat_per_study"].append(cat_sum_df["sum"].std())
        cat_sums = cat_sum_df.select("sum")
        df3 = pl.concat([n_col, cat_sums], how = "horizontal")
        df3 = df3.rename({"sum":"n_categories"})
        if write_csv:
            df3.write_csv(f"output/study_sample_size_n_{category_type}.csv")
   
    df_descr = pl.DataFrame(dct, schema=list(dct.keys()))
    if write_csv:
        df_descr.write_csv("output/descriptives.csv")
    
    return df_descr

# =============================================================================
# GET PRIORITISATION DESCRIPTIVES
# =============================================================================
def get_prioritisation_descriptives(path: str | Path,
                                    write_csv: bool = False) -> pl.DataFrame:
    """
    input the data from the prioritisation exercise and return a pl.dataframe
    with descriptive statistics. Optional write_csv argument
    """
    pdat = pl.read_csv(path)

    pres = {
            "row": [],
            "mean": [],
            "sd": [],
            "median": [],
            "q1": [],
            "q3": [],
            "iqr": []
            }
    
    
    for col in pdat.columns:
        pres["row"].append(col)
        pres["mean"].append(pdat[col].mean())
        pres["sd"].append(pdat[col].std())
        pres["median"].append(pdat[col].median())
        pres["q1"].append(pdat[col].quantile(0.25))
        pres["q3"].append(pdat[col].quantile(0.75))
        pres["iqr"].append(pdat[col].quantile(0.75) - pdat[col].quantile(0.25))
        
        
    pres_df = pl.DataFrame(pres, strict=False)
        
    pres_df.write_csv("output/prioritisation_descriptives.csv")

