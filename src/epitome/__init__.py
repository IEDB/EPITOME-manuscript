"""
EPITOME: extraction of epitope data (peptides, MHC molecules) from immunology papers.

Typical pipeline:

    from epitome import extract_elements_directory, identify_peptides, judge_peptides_moe

    papers = extract_elements_directory(input_dir, output_dir)
    for filename, paper in papers.items():
        peptides = identify_peptides(paper, client, model=model_name)
        peptides = judge_peptides_moe(peptides, paper['Full text'], client, model_name)
"""
from .assays import get_assay_types, identify_assays
from .config import DEFAULT_MODEL, QUERIES, SYSTEM_PROMPT
from .entities import (
    create_hit_table_for_app,
    identify_entities_from_pages,
    identify_hla,
    identify_peptides,
    judge_peptides_moe,
)
from .epitopes import QUESTIONS, epitope_structure_defines, get_peptide_mhc, get_source_organism, peptide_table
from .ingestion import extract_elements_basic, extract_elements_directory
from .taxonomy import species_conversion
from .ols import standardize_mhc_name_ols, standardize_organism_name_ols

__all__ = [
    'DEFAULT_MODEL', 'QUERIES', 'SYSTEM_PROMPT',
    'extract_elements_basic', 'extract_elements_directory',
    'identify_peptides', 'identify_hla', 'identify_entities_from_pages', 'judge_peptides_moe',
    'create_hit_table_for_app', 'identify_assays', 'get_assay_types',
    'get_source_organism', 'get_peptide_mhc', 'epitope_structure_defines', 'peptide_table', 'QUESTIONS',
    'species_conversion', 'standardize_mhc_name_ols', 'standardize_organism_name_ols',
]
