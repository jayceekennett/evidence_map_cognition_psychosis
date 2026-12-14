#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: jayceekennett
"""

from dataclasses import dataclass
from typing import Any

'''
Classes and dataclasses created to aid the cleaning of the raw EPPI json file
'''


# =============================================================================
# NORMALISE STRING
# =============================================================================

def normalise(word: str) -> str:
    """make lower and strip whitespace for a string"""
    
    word = word.lower().strip()
    return word


# =============================================================================
# CODING DICT
# =============================================================================
class CodingDict:
    """
    container for codes and their attribute IDs
    """
    def __init__(self, n_codes: int, 
                 codes_ids: dict[str, int], 
                 codes_hierarchy: dict[str, Any]):
        
        self.n_codes = n_codes
        self.codes_ids = codes_ids
        self.codes_hierarchy =  codes_hierarchy
    
    def show_code_list(self):
        print("Codes in study:")
        for k, v in self.codes_hierarchy.items():
            print(f"{k}")
            for path in v.keys():
                print(f"- {path}")
            

# =============================================================================
# LINK
# =============================================================================
@dataclass
class Link:
    link_id: int
    links_from: str
    links_to: str
    
# =============================================================================
# CODE
# =============================================================================
@dataclass   
class Code:
    code_id: int
    name: str
    full_path: str
    path_indices: list[tuple[int, str]]
    links: list[str]
   
# =============================================================================
# CODE REGISTRY
# =============================================================================
class CodeRegistry:
    """
    a list of Code objects which is searchable by code name
    """
    def __init__(self,
                 code_list: list[Code]):
    
        self.code_list = code_list
        self.codes_by_name = {}
        
    def get_codes_by_name(self):
        self.codes_by_name = {code.name: code for code in self.code_list}
        
    def search_codes_by_name(self, name):
        return self.codes_by_name[name]

# =============================================================================
# EXTRACT LINK BETWEEN CODES
# =============================================================================
def get_one_code_link(code_entry: dict[str, Any],
                      study_name: str,
                      codes_to_change: dict[str,str]) -> Link:
    """
    create a single link given a code entry
    """
    
    full_path = code_entry["key"]["fullPath"]
    path_list = full_path.split("\\")
    
    if full_path in codes_to_change.keys():
        name = codes_to_change[full_path]
    else:
        name = path_list[-1]

    link = Link(
        link_id=0,
        links_from=normalise(study_name),
        links_to=normalise(name))
    
    return link
        
# =============================================================================
# STUDY
# =============================================================================
class Study:
    """
    a container for information about a single study.
    Attributes:
        -EPPI internal item ID
        -study
        -short title
        -included flag
        -list of  Link objects for the study
        -list of Code objects for the study
        -list of code names as strings
        -number of participants with psychosis
        -participant diagnoses
        -control groups
        -study design
    """
    
    def __init__(self,
                 item_id: int,
                 title: str,
                 short_title: str,
                 included: bool):
        
        self.item_id = item_id
        self.title = title
        self.short_title = short_title
        self.included = included
        self.coding_links = []
        self.coding_list = []
        self.simple_code_list = []
        self.clinical_n = None
        self.conditions = []
        self.control_group = []
        self.methodology = []
    
    def get_n(self,
              study_coding: list[dict[str, Any]],
              psychosis_n_code_dict: list[int]):
        """get number of participants"""
        for study_code in study_coding:
            if study_code["key"]["attId"] in psychosis_n_code_dict.values():
                psychosis_n_code = study_code
                psychosis_n = psychosis_n_code["key"]["attName"]
                self.clinical_n = psychosis_n
                
    def get_study_info(self,
                       study_coding: list[dict[str, Any]],
                       psychosis_condition_code_dict: dict[str, int],
                       methodology_code_dict: dict[str, int],
                       control_code_dict: dict[str, int]):
        """add study characteristics info from EPPI export data"""
        
        for study_code in study_coding:
            if study_code["key"]["attId"] in psychosis_condition_code_dict.values():
                psychosis_condition_code = study_code
                psychosis_condition = psychosis_condition_code["key"]["attName"]
                self.conditions.append(psychosis_condition)
            
            if study_code["key"]["attId"] in methodology_code_dict.values():
                method = study_code["key"]["attName"]
                self.methodology.append(method)
            
            if study_code["key"]["attId"] in control_code_dict.values():
                control = study_code["key"]["attName"]
                self.control_group.append(control)
        
        
    def add_links(self, study_coding: list[dict[str, Any]], codes_to_change):
        """add list of Links from study coding data"""
        
        coding_links = []
        for study_code in study_coding:
            code_link = get_one_code_link(study_code, self.short_title, codes_to_change)
            coding_links.append(code_link)
            
        self.coding_links = coding_links  
        
    def add_codes(self, code_registry: CodeRegistry):
        """use links and CodeRegistry to populate coding_list"""
        
        
        for link in self.coding_links:
            to = link.links_to
            code = code_registry.search_codes_by_name(to)
            self.coding_list.append(code)
            self.simple_code_list.append(code.full_path)
        
    def display(self, codes: list[Link], coding_dict: CodingDict) -> tuple:
        """return specified attributes of a single code"""
        
        to_show = []
        for code in codes:
            if code not in coding_dict.codes_ids.keys():
                try:
                    info = getattr(self, code)
                    to_show.append(info)
                except AttributeError:
                    print(f"Code {code} not found in study")
                 
        # check if desired field is a core attribute of class Study
        for code in codes:
            try:
                info = getattr(self, code)
                to_show.append(info)
            except AttributeError:
                print(f"Field {code} not found in study")
        return tuple(to_show)    
  
