"""
Per-peptide epitope fields: the source organism (asked of the VLM with the peptide's context, then standardized
to NCBI Taxonomy), the MHC alleles presenting it (asked of the VLM, then standardized), the epitope object type
(asked of the VLM: a peptide from a natural protein, or one with no natural source), and the epitope structure
defines (assigned from peptide length and MHC class, as per the curation manual). peptide_table runs all four
over every peptide in a paper.
"""
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

from openai import OpenAI

from .config import DEFAULT_K_TOKENS, DEFAULT_LOOKUP, DEFAULT_MODEL, LOOKUPS, OLS_LOOKUP, QUERIES, SYSTEM_PROMPT
from .entities import identify_hla
from .llm import (as_list, create_multimodal_context, create_prompt_peptide, evaluate_expression,
                  query_lm)
from .mhc import mhc_allele_to_class, standardize_mhc_name
from .taxonomy import species_conversion

EXACT_EPITOPE = 'Exact Epitope'
EPITOPE_CONTAINING_REGION = 'Epitope Containing Region/Antigenic Site'

# The per-peptide questions peptide_table asks the VLM, in the order it asks them.
QUESTIONS = ('organism', 'mhc', 'object_type')


def get_source_organism(peptide: str, occurrences: Dict, paper: Union[str, Dict], client: OpenAI,
                        model: str = DEFAULT_MODEL, prompt: str = SYSTEM_PROMPT,
                        query: str = QUERIES['organism_id']['instruction'],
                        shortnames: Optional[str] = None, sections: Optional[Sequence[str]] = None,
                        exclude_sections: Optional[Sequence[str]] = None,
                        k_tokens: int = DEFAULT_K_TOKENS,
                        lookup: str = DEFAULT_LOOKUP, standardize: bool = True,
                        text_first: bool = False) -> Tuple[str, Optional[float], Optional[Dict]]:
    """
    Ask the VLM for the species of the protein a peptide comes from, and standardize it to its NCBI Taxonomy entry
    (see taxonomy.species_conversion). With standardize=False the raw response is returned without the lookup, so a
    whole run can be standardized afterwards with one lookup per distinct name (taxonomy.standardize_organisms).

    :param peptide: epitope linear sequence of peptide
    :param occurrences: the peptide's occurrences, as returned by identify_peptides
    :param paper: extracted document dict (see ingestion.py), or text to use as-is
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param query: user prompt asking for the source organism
    :param shortnames: shortname string (how the peptide is referred to in the paper), if known
    :param sections: sections of the paper to include (e.g. ['Results', 'Methods']), all of it if None
    :param exclude_sections: sections of the paper to leave out (e.g. ['References'])
        (selecting or excluding sections needs paper to be the extracted document dict)
    :param k_tokens: number of least confident tokens the confidence averages over
    :param lookup: 'default' to resolve the species with the NCBI E-utilities, 'ols' to resolve it against
        NCBITaxon via the Ontology Lookup Service (see taxonomy.species_conversion)
    :param standardize: look the response up now (True) or leave that to a later pass (False: cleaned result None)
    :param text_first: paper text before the peptide in the prompt, so an inference server with prefix caching
        prefills the (identical) text once per paper rather than once per question (see llm.create_prompt_peptide)
    :return: (raw response, confidence, cleaned result), confidence being get_logprobs_lowest_k of the response
        and the cleaned result species_conversion's taxonomy dict, or None if no taxonomy entry was found (or
        standardize is False)
    """
    messages = create_prompt_peptide(peptide, create_multimodal_context(occurrences), paper, query,
                                     prompt=prompt, shortnames=shortnames, sections=sections,
                                     exclude_sections=exclude_sections, text_first=text_first)
    response, confidence, _ = query_lm(client, messages, model=model, logprobs=True, k_tokens=k_tokens)
    cleaned = species_conversion(response, client, model, lookup=lookup) \
        if standardize and isinstance(response, str) else None
    return response, confidence, cleaned


def get_peptide_mhc(peptide: str, occurrences: Dict, paper: Union[str, Dict], client: OpenAI,
                    model: str = DEFAULT_MODEL, prompt: str = SYSTEM_PROMPT,
                    query: str = QUERIES['mhc_allele_name']['instruction'],
                    shortnames: Optional[str] = None, sections: Optional[Sequence[str]] = None,
                    exclude_sections: Optional[Sequence[str]] = None,
                    k_tokens: int = DEFAULT_K_TOKENS, synonyms: Optional[dict] = None,
                    lookup: str = DEFAULT_LOOKUP, text_first: bool = False) -> Tuple[str, Optional[float], List[str]]:
    """
    Ask the VLM which MHC allele(s) present a peptide in the assays reported, and standardize them against the
    MHC synonym dictionary.

    :param peptide: epitope linear sequence of peptide
    :param occurrences: the peptide's occurrences, as returned by identify_peptides
    :param paper: extracted document dict (see ingestion.py), or text to use as-is
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param query: user prompt asking for the peptide's MHC alleles
    :param shortnames: shortname string (how the peptide is referred to in the paper), if known
    :param sections: sections of the paper to include (e.g. ['Results', 'Methods']), all of it if None
    :param exclude_sections: sections of the paper to leave out (e.g. ['References'])
        (selecting or excluding sections needs paper to be the extracted document dict)
    :param k_tokens: number of least confident tokens the confidence averages over
    :param synonyms: MHC allele name synonyms used for standardization, defaults to the packaged ones
    :param lookup: 'default' to standardize alleles with the packaged synonym dictionary, 'ols' to standardize
        them against MRO via the Ontology Lookup Service (see ols.standardize_mhc_name_ols)
    :param text_first: paper text before the peptide in the prompt (see get_source_organism)
    :return: (raw response, confidence, standardized alleles), the alleles being those of the response that the
        lookup recognizes (empty if the VLM found none)
    """
    messages = create_prompt_peptide(peptide, create_multimodal_context(occurrences), paper, query,
                                     prompt=prompt, shortnames=shortnames, sections=sections,
                                     exclude_sections=exclude_sections, text_first=text_first)
    response, confidence, _ = query_lm(client, messages, model=model, logprobs=True, k_tokens=k_tokens)
    alleles = evaluate_expression(response) if isinstance(response, str) else None
    return response, confidence, _standardized_alleles(as_list(alleles), synonyms, lookup)

OBJECT_TYPES = tuple(QUERIES['object_type']['allowed_values'])


def parse_object_type(text: str) -> str:
    """
    The allowed object type a VLM response names ('Peptide from protein' or 'Peptide, no natural source'),
    matched case-insensitively after stripping quotes and punctuation; raises ValueError if the response names
    neither or both, so query_lm re-asks.
    """
    cleaned = re.sub(r'[\s"\'`*.]+', ' ', text or '').strip().lower()
    matches = [t for t in OBJECT_TYPES if re.sub(r'[\s"\'`*.]+', ' ', t).strip().lower() in cleaned]
    if len(matches) != 1:
        raise ValueError(f"expected one of {OBJECT_TYPES}, got {text!r}")
    return matches[0]


def get_object_type(peptide: str, occurrences: Dict, paper: Union[str, Dict], client: OpenAI,
                    model: str = DEFAULT_MODEL, prompt: str = SYSTEM_PROMPT,
                    query: str = QUERIES['object_type']['instruction'],
                    shortnames: Optional[str] = None, sections: Optional[Sequence[str]] = None,
                    exclude_sections: Optional[Sequence[str]] = None,
                    k_tokens: int = DEFAULT_K_TOKENS, text_first: bool = True) -> Tuple[Optional[str], Optional[float], str]:
    """
    Ask the VLM whether a peptide is a sequence from a natural protein ('Peptide from protein') or a synthetic,
    mutated or otherwise engineered one ('Peptide, no natural source'), the IEDB epitope object type.

    Unlike the other per-peptide queries this puts the paper text before the peptide by default (text_first), so a
    prefix-caching server prefills the text once per paper: the answers are the same and the queries ~2x faster.

    :param peptide: epitope linear sequence of peptide
    :param occurrences: the peptide's occurrences, as returned by identify_peptides
    :param paper: extracted document dict (see ingestion.py), or text to use as-is
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param query: user prompt asking for the object type
    :param shortnames: shortname string (how the peptide is referred to in the paper), if known
    :param sections: sections of the paper to include (e.g. ['Results', 'Methods']), all of it if None
    :param exclude_sections: sections of the paper to leave out (e.g. ['References'])
        (selecting or excluding sections needs paper to be the extracted document dict)
    :param k_tokens: number of least confident tokens the confidence averages over
    :param text_first: paper text before the peptide in the prompt (see llm.create_prompt_peptide)
    :return: (object type, confidence, raw response), the object type being one of OBJECT_TYPES, or None if the
        query failed or the response could not be parsed (the raw response then starts with '[' and says why)
    """
    messages = create_prompt_peptide(peptide, create_multimodal_context(occurrences), paper, query,
                                     prompt=prompt, shortnames=shortnames, sections=sections,
                                     exclude_sections=exclude_sections, text_first=text_first)
    response, confidence, _ = query_lm(client, messages, model=model, logprobs=True, k_tokens=k_tokens,
                                       parsing_func=parse_object_type)
    if isinstance(response, str) and response in OBJECT_TYPES:
        return response, confidence, response
    return None, confidence, response if isinstance(response, str) else str(response)


def _standardized_alleles(alleles, synonyms: Optional[dict], lookup: str = DEFAULT_LOOKUP) -> List[str]:
    """
    The MHC names of `alleles` that the lookup recognizes, standardized: valid names from the packaged synonym
    dictionary, or, with lookup='ols', MRO allele names (the MRO label with its entity kind removed).
    """
    if lookup not in LOOKUPS:
        raise ValueError(f"lookup must be one of {LOOKUPS}, not {lookup!r}")
    names = (m for m in alleles if isinstance(m, str))
    if lookup == OLS_LOOKUP:
        from .ols import split_mro_kind, standardize_mhc_name_ols

        matches = (standardize_mhc_name_ols(m) for m in names)
        return [split_mro_kind(m['label'])[0] for m in matches if m is not None and m.get('label')]
    standardized = (standardize_mhc_name(m, synonyms=synonyms) for m in names)
    return [m for m in standardized if m is not None]


def _allele_class(allele: str, allele_to_class: dict, synonyms: Optional[dict]) -> Optional[str]:
    """
    An allele's MHC class, trying the name as given and then its valid name from the synonym dictionary (an MRO
    allele name is not always a key of the class dictionary: MRO's 'HLA-DRB1*04:01' is the dictionary's
    'HLA-DRA*01:01/DRB1*04:01').
    """
    if allele in allele_to_class:
        return allele_to_class[allele]
    valid_name = standardize_mhc_name(allele, synonyms=synonyms)
    return allele_to_class.get(valid_name) if valid_name else None


def epitope_structure_defines(peptide: str, mhc_allele_peptide: Union[str, List, None], mhc_alleles_paper: List,
                              synonyms: Optional[dict] = None, allele_to_class: Optional[dict] = None,
                              lookup: str = DEFAULT_LOOKUP) -> Tuple[str, Set[str], bool, List[str]]:
    """
    Logic as per curation manual to define the Epitope structure defines field: if any of the peptide's MHC
    alleles is Class I, a peptide of 12+ residues is an Epitope Containing Region/Antigenic Site; otherwise
    (Class II) one of 16+ residues is. Shorter peptides are Exact Epitopes.

    :param peptide: linear peptide sequence e.g. GILGFVFTL
    :param mhc_allele_peptide: peptide-associated MHC allele names, output from peptide-centric VLM query
        (a list literal string), or already a list
    :param mhc_alleles_paper: MHC allele list extracted from full paper, used if no peptide-associated
        allele can be standardized
    :param synonyms: MHC allele name synonyms used for standardization, defaults to the packaged ones
    :param allele_to_class: MHC molecule name -> class ('Class I' or 'Class II'), defaults to the packaged one
    :param lookup: 'default' to standardize alleles with the packaged synonym dictionary, 'ols' to standardize
        them against MRO via the Ontology Lookup Service
    :return: (structure defines, MHC classes, whether the alleles were peptide-specific, standardized alleles)
    """
    if allele_to_class is None:
        allele_to_class = mhc_allele_to_class()
    alleles = evaluate_expression(mhc_allele_peptide) if isinstance(mhc_allele_peptide, str) else mhc_allele_peptide
    specific = isinstance(alleles, (list, tuple, set))
    alleles_corrected = _standardized_alleles(alleles, synonyms, lookup) if specific else []
    if not alleles_corrected:
        alleles_corrected = _standardized_alleles(mhc_alleles_paper, synonyms, lookup)
        specific = False
    classes = {mhc_class for mhc_class in
               (_allele_class(m, allele_to_class, synonyms) for m in alleles_corrected) if mhc_class}
    max_exact_length = 11 if 'Class I' in classes else 15
    structure = EPITOPE_CONTAINING_REGION if len(peptide) > max_exact_length else EXACT_EPITOPE
    return structure, classes, specific, alleles_corrected


def peptide_table(peptides: Dict, paper: Union[str, Dict], client: OpenAI, model: str = DEFAULT_MODEL,
                  mhc_alleles_paper: Optional[List[str]] = None, prompt: str = SYSTEM_PROMPT,
                  sections: Optional[Sequence[str]] = None, exclude_sections: Optional[Sequence[str]] = None,
                  k_tokens: int = DEFAULT_K_TOKENS, synonyms: Optional[dict] = None,
                  allele_to_class: Optional[dict] = None, shortnames: Optional[Dict[str, str]] = None,
                  lookup: str = DEFAULT_LOOKUP, standardize_organisms: bool = True,
                  questions: Sequence[str] = QUESTIONS, text_first: bool = False) -> Dict:
    """
    Per-peptide epitope fields for a whole paper: the source organism (get_source_organism), MHC alleles
    (get_peptide_mhc) and object type (get_object_type) from the VLM, then the epitope structure defines
    (epitope_structure_defines) from the peptide's length and the class of those alleles.

    :param peptides: peptide -> occurrences, as returned by identify_peptides
    :param paper: extracted document dict (see ingestion.py), or text to use as-is
    :param client: openai client
    :param model: model name
    :param mhc_alleles_paper: MHC names found anywhere in the paper, the fallback when a peptide has no
        recognized allele of its own; taken from identify_hla(paper) if None and paper is the document dict
    :param prompt: system prompt
    :param sections: sections of the paper to include (e.g. ['Results', 'Methods']), all of it if None
    :param exclude_sections: sections of the paper to leave out (e.g. ['References'])
        (selecting or excluding sections needs paper to be the extracted document dict)
    :param k_tokens: number of least confident tokens a confidence averages over
    :param synonyms: MHC allele name synonyms used for standardization, defaults to the packaged ones
    :param allele_to_class: MHC molecule name -> class ('Class I' or 'Class II'), defaults to the packaged one
    :param shortnames: peptide -> shortname string, if known
    :param lookup: how MHC and organism names are standardized: 'default' uses the packaged MHC synonym
        dictionary and the NCBI E-utilities, 'ols' uses MRO and NCBITaxon through the Ontology Lookup Service
        (see ols.py). Recorded per peptide as 'lookup'.
    :param standardize_organisms: resolve each organism response to NCBI Taxonomy as it is answered (True), or
        store only the raw response ('taxonomy' and 'tax_id' None) for a later pass over the distinct names
        (taxonomy.standardize_organisms), which needs one lookup per name instead of one per peptide and replicate
    :param questions: which of the VLM questions to ask, a subset of QUESTIONS ('organism', 'mhc', 'object_type');
        the fields of a question not asked are None, and the structure defines then rest on the paper-level alleles
    :param text_first: put the paper text before the peptide in the organism and MHC prompts too (the object type
        prompt always does), so a prefix-caching server prefills a paper's text once instead of once per question;
        the content is the same, only its order changes. Recorded per peptide as 'text_first'
    :return: peptide -> {'organism_id', 'organism_id_confidence', 'taxonomy', 'tax_id', 'mhc_allele_name',
        'mhc_allele_name_confidence', 'mhc_alleles', 'object_type', 'object_type_confidence', 'object_type_raw',
        'epitope_structure_defines', 'mhc_classes', 'mhc_specific_to_peptide'}, where the raw VLM responses are
        the '*_name'/'organism_id'/'object_type_raw' entries, 'object_type' is one of OBJECT_TYPES or None, and
        'mhc_specific_to_peptide' says whether the classes came from the peptide's own alleles
    """
    unknown = set(questions) - set(QUESTIONS)
    if unknown:
        raise ValueError(f'unknown questions {sorted(unknown)}; choose from {QUESTIONS}')
    if mhc_alleles_paper is None:
        mhc_alleles_paper = list(identify_hla(paper, client, model=model, prompt=prompt, k_tokens=k_tokens)) \
            if isinstance(paper, dict) else []
    shortnames = shortnames or {}
    table = {}
    for peptide, occurrences in peptides.items():
        context = {'paper': paper, 'client': client, 'model': model, 'prompt': prompt, 'sections': sections,
                   'exclude_sections': exclude_sections, 'k_tokens': k_tokens,
                   'shortnames': shortnames.get(peptide)}
        organism, organism_confidence, taxonomy = get_source_organism(
            peptide, occurrences, lookup=lookup, standardize=standardize_organisms, text_first=text_first, **context) \
            if 'organism' in questions else (None, None, None)
        mhc_response, mhc_confidence, alleles = get_peptide_mhc(
            peptide, occurrences, synonyms=synonyms, lookup=lookup, text_first=text_first, **context) \
            if 'mhc' in questions else (None, None, None)
        object_type, object_type_confidence, object_type_raw = get_object_type(peptide, occurrences, **context) \
            if 'object_type' in questions else (None, None, None)
        structure, classes, specific, alleles_used = epitope_structure_defines(
            peptide, alleles, mhc_alleles_paper, synonyms=synonyms, allele_to_class=allele_to_class,
            lookup=lookup)
        table[peptide] = {
            'organism_id': organism,
            'organism_id_confidence': organism_confidence,
            'taxonomy': taxonomy,
            'tax_id': taxonomy['taxid'] if taxonomy else None,
            'mhc_allele_name': mhc_response,
            'mhc_allele_name_confidence': mhc_confidence,
            'mhc_alleles': alleles_used,
            'object_type': object_type,
            'object_type_confidence': object_type_confidence,
            'object_type_raw': object_type_raw,
            'epitope_structure_defines': structure,
            'mhc_classes': classes,
            'mhc_specific_to_peptide': specific,
            'lookup': lookup,
            'text_first': text_first,
        }
    return table
