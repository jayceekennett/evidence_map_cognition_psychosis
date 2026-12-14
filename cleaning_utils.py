#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: jayceekennett
"""
import json
from pathlib import Path
from typing import Any
from em_classes import CodingDict, Study, Code, CodeRegistry, normalise
import polars as pl

'''
Helper functions to transform the raw EPPI json output into csv files
to be used for analysis, using the classes and dataclasses in em_classes.py
'''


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


# =============================================================================
# LOAD DATA FROM JSON
# =============================================================================
def get_data(path):
    """
    load and return a json file from a specified path
    """
    
    path = Path(path)
    raw_export = json.loads(path.read_text(encoding="utf-8"))
    return raw_export

# =============================================================================
# GET CODE LIST
# =============================================================================
def get_code_list(data: dict[str, Any], codes_to_change: dict[str, str]) -> list[Code]:
    """
    create list of Code(s) from a nested dict
    """    
    
    attributes = data["attributes"]
    code_list= []
    for att in attributes:
        
        path_list = att["fullPath"].split("\\")
        
        path_indices = [(i+1, p) for i, p in enumerate(path_list)]
        
        if att["fullPath"] in codes_to_change.keys():
            name = codes_to_change[att["fullPath"]]
        else:
            name = normalise(att["attName"])
        
        code = Code(code_id=att["attId"],
                    name=name,
                    full_path=att["fullPath"],
                    path_indices=path_indices,
                    links=[]
                    )
        code_list.append(code)
    return code_list


# =============================================================================
# CREATE CODING DICT
# =============================================================================
def create_coding_dict(data: dict[str, Any]) -> CodingDict:
    """
    create CodingDict from a nested dictionary
    """
    
    codes_dict = {}
    for code in data["attributes"]:
        name = code["fullPath"]
        codes_ids = code["attId"]
        codes_dict[name] = codes_ids
        n_codes = len(data["attributes"])

    cd_keys = list(codes_dict.keys())
    
    top_level_keys = []

    for key in cd_keys:
        pathlist = key.split("\\")
        upper_path = pathlist[0]
        if upper_path in top_level_keys:
            continue
        else:
            top_level_keys.append(upper_path)

    codes_clean = {}
    for upper_path in top_level_keys:
        for k, v in codes_dict.items():
            if upper_path not in k:
                continue
            else:
                try:
                    codes_clean[upper_path][k] = v
                except KeyError:
                    codes_clean[upper_path] = {k: v}
    
    coding_dict = CodingDict(n_codes = n_codes,
                             codes_ids = codes_dict,
                             codes_hierarchy = codes_clean)
    return coding_dict

# =============================================================================
# CREATE STUDY OBJECT
# =============================================================================
def create_study(item: dict[str, Any], 
                 code_registry: CodeRegistry,
                 psychosis_n_dict: dict[str, int],
                 condition_dict: dict[str, int],
                 methodology_dict: dict[str, int],
                 control_dict: dict[str, int],
                 codes_to_change: dict[str, str]) -> Study:
    """
    create a single Study object from an entry in the list of dicts
    data["items"]
    """
    item_id = item.get("itemId")
    title = item.get("title")
    short_title = item.get("shortTitle")

    if "Included" in item.get("state"):
        included = True
    else: 
        included = False
      
    study = Study(item_id, title, short_title, included)
    study.add_links(item["codingsList"], codes_to_change)
    
    study.add_codes(code_registry)
    
    study.get_n(item["codingsList"], psychosis_n_dict)
    
    study.get_study_info(item["codingsList"],
                         condition_dict,
                         methodology_dict,
                         control_dict)
    return study

# =============================================================================
# GET ALL STUDIES
# =============================================================================
def create_all_studies(data: dict[str, Any],
                       code_registry: CodeRegistry,
                       coding_dict: CodingDict,
                       psychosis_n_dict,
                       condition_dict,
                       methodology_dict,
                       control_dict,
                       codes_to_change) -> list[Study]:
    """
    create a list of Study objects from a nested dict
    """
    
    all_studies = []
    items = data["items"]
    for item in items:
        study = create_study(item,
                             code_registry,
                             psychosis_n_dict,
                             condition_dict,
                             methodology_dict,
                             control_dict,
                             codes_to_change)

        all_studies.append(study)
    return all_studies

# =============================================================================
# LOAD JSON FILE AND RETURN A COPY
# =============================================================================
def load_data(path: str):
    """
    load a json file from a specified string and return
    the file and a copy of it
    """
    raw = get_data(path)
    data = raw.copy()
    return raw, data

# =============================================================================
# CREATE CODING OBJECTS
# =============================================================================
def create_coding_objs(data: dict[str, Any], 
                       codes_to_change: dict[str, str]
                       ) -> tuple[CodingDict,list[Code], CodeRegistry]:
    """
    Returns CodingDict, list[Code], CodeRegistry
    from a nested dict
    """
    
    coding_dict = create_coding_dict(data)
    code_list = get_code_list(data, codes_to_change)
    code_registry = CodeRegistry(code_list)
    code_registry.get_codes_by_name()
    return coding_dict, code_list, code_registry


# =============================================================================
# CREATE DATAFRAME
# =============================================================================
def create_df(all_studies: list[Study], 
              coding_dict: CodingDict) -> pl.DataFrame:
    """
    Returns a pl.Dataframe of all study level codng
    using a list of Study objects and a CodingDict
    """
    
    code_names = list(coding_dict.codes_ids.keys())
    code_index_name = [(i, c) for i, c in enumerate(code_names)]
    
    df_dict = {}
    
    for study in all_studies:
        if study.short_title in df_dict.keys():
            if f"{study.short_title}c" in df_dict.keys():
                study.short_title = f"{study.short_title}d"
            
            elif f"{study.short_title}b" in df_dict.keys():
                study.short_title = f"{study.short_title}c"
            else:
                study.short_title = f"{study.short_title}b"
                
        df_dict[study.short_title] = ["NA"] * len(code_names)
   
    for study in all_studies:
        name = study.short_title
        for ci in code_index_name:
            idx, code_name = ci
            if code_name in study.simple_code_list:
                df_dict[name][idx] = 1
                
    df_vertical = pl.DataFrame(df_dict, strict=False)
    
    #transpose
    df_horizontal = df_vertical.transpose(include_header=True)
    
    # rename
    colnames = df_horizontal.columns
    code_names.insert(0, "short_title")
    df = df_horizontal.rename(dict(zip(colnames, code_names)))
                
    return df

# =============================================================================
# GET CODING ID DICTIONARIES
# =============================================================================
def get_coding_id_dicts(coding_dict: CodingDict):
    """
    return 3 dictionaries containing the names/paths of codes
    relating to study charcteristics
    """
    psychosis_n_dict = {}
    methodology_dict = {}
    control_dict = {}
    condition_dict = {}

    for k, v in coding_dict.codes_hierarchy["Study and Sample"].items():
        if "Study and Sample\\Sample Size\\n of Participants (Psychosis)\\" in k:
            key = k.split(sep="\\")[-1]
            psychosis_n_dict[key] = v
            
        if "Study and Sample\\Study Methodology\\" in k:
     
            key = k.split(sep="\\")[-1]
            methodology_dict[key] = v
            
        if "Study and Sample\\Control Group\\" in k:
            key = k.split(sep="\\")[-1]
            control_dict[key] = v
         
        if "Study and Sample\\Condition \\" in k:
            split = k.split(sep="\\")
            if "Schizoaffective" in split:
                key = " ".join(split[2:])
            else:
                key = split[-1]
            condition_dict[key] = v
            
    return psychosis_n_dict, methodology_dict, control_dict, condition_dict
            

# =============================================================================
# GET STUDY INFO
# =============================================================================
def get_all_study_info(all_studies: list[Study]) -> pl.DataFrame:
    """
    Returns a dictionary of study characteristics for each
    Study in a list[Study]
    """
    info_dict = {}
    for study in all_studies:
        
        methods = ",".join(study.methodology)
        n = study.clinical_n
        conditions = ",".join(study.conditions)
        controls = ",".join(study.control_group)
        tup = (methods, n, conditions, controls)
        info_dict[study.short_title] = tup
        
    return info_dict

# =============================================================================
# LOAD SAMPLE SIZE DF FROM CSV
# =============================================================================

def load_sample_size_df(path: str | Path) -> pl.DataFrame:
    """
    load the csv of sample sizes, extract study labels and sample sizes,
    format and return as a pl.DataFrame
    """
    
    df_ss = pl.read_csv(path)
    raw_studlabs = df_ss["short_title"].to_list()
    new_studlabs = []
    residual = []
    for studlab in raw_studlabs:
        if studlab not in new_studlabs:
            new_studlabs.append(studlab)
        else:
            if f"{studlab}b" not in new_studlabs:
                new_studlabs.append(f"{studlab}b")
            else:
                if f"{studlab}c" not in new_studlabs:
                    new_studlabs.append(f"{studlab}c")
                else:
                    if f"{studlab}d" not in new_studlabs:
                        new_studlabs.append(f"{studlab}d")
                    else:
                        residual.append(studlab)
    new_studlabs = pl.DataFrame(new_studlabs)
    df_ss1 = pl.concat([new_studlabs, df_ss], how = "horizontal")
    df_ss2 = df_ss1.drop("short_title")
    df_ss2 = df_ss2.rename({"column_0": "short_title",
                            "n of Participants (Psychosis)" : "psychosis_sample_size"})
    return df_ss2


# =============================================================================
# GET ALL OBEJCTS
# =============================================================================
def get_all_objects(path, codes_to_change):
    """
    load EPPI json export and return formatted pl.DataFrame, CodingDict,
    CodeRegistry, and list[Study]
    """
    
    raw, data = load_data(path)
    coding_dict, code_list, code_registry = create_coding_objs(data, codes_to_change)
    psychosis_n_dict, methodology_dict, control_dict, condition_dict = get_coding_id_dicts(coding_dict)
    
    all_studies = create_all_studies(data, 
                                     code_registry,
                                     coding_dict,
                                     psychosis_n_dict,
                                     condition_dict,
                                     methodology_dict,
                                     control_dict,
                                     codes_to_change)    

    df = create_df(all_studies, coding_dict)
    
    return df, coding_dict, code_registry, all_studies


# =============================================================================
#  CLEAN/SAVE JSON
# =============================================================================
def clean_json(path: str | Path,
               codes_to_change: list[str],
               save_csv: bool = False):
    """
    full pipeline to transform, clean, and save EPPI json to csv files for analysis and 
    em_classes objects. Optional save_csv argument with default False. Returns 
    formatted pl.DataFrame, CodingDict, CodeRegistry, and list[Study]
    """
    
    df, coding_dict, code_registry, all_studies = get_all_objects(path, codes_to_change)
    
    # --------------------------- 
    # add study info to df
    # ---------------------------
    
    info_dict = get_all_study_info(all_studies)
    df_info = pl.DataFrame(info_dict)
    df_info = df_info.transpose(include_header = True)
    
    new_names = ["short_title", "methodology","n_psychosis", "conditions", "controls"]
    df_info = df_info.rename(dict(zip(df_info.columns, new_names)))
    df_joined = df_info.join(df, on="short_title", how="inner")


    # ---------------------------
    # format colnames
    # ---------------------------
    
    colnames_to_change = {
    "Factors\\Physical Health\\Physical Comorbidity\\Fatigue" : "Factors\\Physical Health\\Physical Comorbidity\\Comorbid Fatigue",
    "Factors\\Substance Use\\Substance Use" : "Factors\\Substance Use\\Substance Use (subcode)",
    "Factors\\Metabolic\\Exercise\\Exercise" : "Factors\\Metabolic\\Exercise\\Exercise (subcode)",
    "Factors\\Stressful Life Events\\Childhood Issues\\Aggression" : "Factors\\Stressful Life Events\\Childhood Issues\\Childhood Aggression",
    "Factors\\Physical Health\\Physical Comorbidity\\Brain Injury" : "Factors\\Physical Health\\Physical Comorbidity\\Comorbid Brain Injury",
    "Factors\\Physical Health\\Physical Comorbidity\\Narcolepsy" : "Factors\\Physical Health\\Physical Comorbidity\\Comorbid Narcolepsy",
    "Factors\\Substance Use\\Cannabis\\Cannabis Use Disorder" : "Factors\\Substance Use\\Cannabis\\Cannabis Use Disorder Diagnosis",
    "Factors\\Psychopathology\\Psychiatric Comorbidity\\Schizotypal PD" : "Factors\\Psychopathology\\Psychiatric Comorbidity\\Comorbid Schizotypal PD",
    "Factors\\Blood Markers\\Metabolites (Serum)\\Lactic Acid\\Lactic Acid" : "Factors\\Blood Markers\\Metabolites (Serum)\\Lactic Acid (subcode)",
    }
    
    df_renamed = df_joined.rename(colnames_to_change)


    # ---------------------------
    # simplify names
    # ---------------------------
    
    colnames = df_renamed.columns
    first_names = []
    for name in colnames:
        new_name = name.split(sep="\\")[-1]
        if new_name in first_names:
            first_names.append(name)
        else:
            first_names.append(new_name)
    
    df_simple_names = df_joined.rename(dict(zip(df_joined.columns, first_names)))


    # ---------------------------
    # get raw frequency counts
    # ---------------------------
    counts = {}
    for col in colnames:
        if col in df:
            df = df.with_columns(pl.col(col).cast(pl.Int32(), strict = False))
            counts[col] = df[col].sum()
    
    frequency_counts = pl.DataFrame(counts)
    frequency_counts = frequency_counts.transpose(include_header=True)


# ---------------------------
# save to csv
# ---------------------------
    if save_csv:
        Path("data").mkdir(parents=True, exist_ok=True)  
        
        df.write_csv("data/full_coding2026.csv")
        df_joined.write_csv("data/full_coding_info2026.csv")
        df_simple_names.write_csv("data/full_coding_simple_names2026.csv")
        frequency_counts.write_csv("data/em_frequency_counts2026.csv")
        
    return df, coding_dict, code_registry, all_studies


