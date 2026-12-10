"""
Standardizing MHC molecule names (MRO) and organism names (NCBITaxon) against the EBI Ontology Lookup Service.

OLS is also exposed as an MCP server (see ols_toolcall.py for the LLM-agent route), but its tools are thin
wrappers over the OLS4 REST API, so these functions call that API directly: deterministic, no model in the loop,
one HTTP request per name. Note that OLS's own `exact=true` matches on tokens rather than whole labels (searching
'mouse' that way returns 'Mouse mammary tumor virus' first), so candidates are ranked here instead, comparing the
query against each term's label and synonyms.
"""
import logging
import re
from functools import cache
from typing import Dict, List, Optional, Sequence, Tuple

import requests
from Levenshtein import distance

from .mhc import SUPERSCRIPT_MAP, standardize as standardize_mhc_string

logger = logging.getLogger(__name__)

OLS_SEARCH_URL = "https://www.ebi.ac.uk/ols4/api/search"

MRO_ONTOLOGY = "mro"  # MHC Restriction Ontology - MHC/HLA allele and molecule names
NCBITAXON_ONTOLOGY = "ncbitaxon"  # NCBI organismal classification - organism/species names

SEARCH_FIELDS = "iri,label,obo_id,short_form,ontology_name,synonym,exact_synonyms"

# MRO labels name the kind of entity, e.g. 'HLA-A*02:01 chain', 'HLA-A*02:01 protein complex', 'HLA-A2 serotype';
# the allele name itself is what's left once one of these is removed.
MRO_KINDS = ('mutant protein complex', 'protein complex', 'chain', 'serotype', 'haplotype', 'molecule',
             'locus', 'gene')

# Preferred MRO entity kinds, best first: a paper's "MHC allele name" is a molecule, i.e. a protein complex.
MRO_KIND_PREFERENCE = ('protein complex', 'chain', 'serotype', 'haplotype', 'molecule', 'locus', 'gene')


@cache
def ols_search(name: str, ontology: str, rows: int = 20, exact: bool = False,
               timeout: int = 30) -> Tuple[Dict, ...]:
    """
    Candidate terms from an OLS ontology for a name, best first as OLS ranks them.

    :param name: name to search for
    :param ontology: OLS ontology id, e.g. 'mro' or 'ncbitaxon'
    :param rows: maximum number of candidates to retrieve
    :param exact: whether to match the name against whole labels and synonyms only, rather than searching
    :param timeout: request timeout in seconds
    :return: the raw OLS docs (with 'iri', 'label', 'obo_id', synonyms, ...)
    """
    params = {'q': name, 'ontology': ontology, 'rows': rows, 'fieldList': SEARCH_FIELDS, 'obsoletes': 'false'}
    if exact:
        # Restricted to these fields, OLS's exact search matches a whole label or synonym. Without the
        # restriction it matches tokens instead, so searching 'mouse' returns 'Mouse mammary tumor virus' and
        # several hundred others, with Mus musculus nowhere in the ranking.
        params.update({'exact': 'true', 'queryFields': 'label,synonym'})
    response = requests.get(OLS_SEARCH_URL, timeout=timeout, params=params)
    response.raise_for_status()
    return tuple(response.json().get('response', {}).get('docs', []))


def ols_candidates(name: str, ontology: str, rows: int = 20) -> Tuple[Dict, ...]:
    """
    Candidate terms for a name: those whose label or a synonym is exactly the name, else OLS's ranked search
    results. The exact pass keeps a short name from matching some unrelated term's acronym ('human' scoring
    better against HIV's synonym 'HIV' than against 'Homo sapiens', say).
    """
    return ols_search(name, ontology, rows=rows, exact=True) or ols_search(name, ontology, rows=rows)


def _synonyms(doc: Dict) -> List[str]:
    """A term's label and all its synonyms."""
    names = [doc.get('label')]
    for field in ('exact_synonyms', 'synonym', 'related_synonyms'):
        names.extend(doc.get(field) or [])
    return [n for n in names if n]


def split_mro_kind(label: str) -> Tuple[str, Optional[str]]:
    """An MRO label split into the MHC name and the kind of entity, e.g. 'H2-Kb chain' -> ('H2-Kb', 'chain')."""
    for kind in MRO_KINDS:
        if label.lower().endswith(' ' + kind):
            return label[:-(len(kind) + 1)].strip(), kind
    return label, None


def _score(query: str, doc: Dict, normalize, strip_mro_kind: bool) -> Tuple[int, int, str, Optional[str]]:
    """
    How well a candidate term matches the query: (edit distance, kind preference, matched name, MRO kind). Lower
    sorts better, so an exact match after normalization scores a distance of 0.
    """
    best = (10 ** 6, len(MRO_KIND_PREFERENCE), '', None)
    for name in _synonyms(doc):
        bare, kind = split_mro_kind(name) if strip_mro_kind else (name, None)
        rank = MRO_KIND_PREFERENCE.index(kind) if kind in MRO_KIND_PREFERENCE else len(MRO_KIND_PREFERENCE)
        best = min(best, (distance(normalize(query), normalize(bare)), rank, name, kind))
    return best


def best_ols_match(name: str, ontology: str, normalize=str.lower, strip_mro_kind: bool = False,
                   rows: int = 20, max_distance: Optional[int] = None,
                   kinds: Optional[Sequence[str]] = None) -> Optional[Dict]:
    """
    The OLS term that best matches a name: the candidate whose label or synonym is closest to it after
    normalization, preferring exact matches and, in MRO, the kind of entity listed first in MRO_KIND_PREFERENCE.

    :param name: name to standardize
    :param ontology: OLS ontology id, e.g. 'mro' or 'ncbitaxon'
    :param normalize: applied to both the query and each candidate name before comparing them
    :param strip_mro_kind: whether to compare against MRO labels with their entity kind removed
        (so 'HLA-A*02:01' matches the label 'HLA-A*02:01 chain')
    :param rows: maximum number of candidates to consider
    :param max_distance: reject the best match if its edit distance exceeds this; None accepts any match
    :param kinds: restrict MRO matches to these entity kinds, e.g. ('protein complex',)
    :return: {'query', 'label', 'curie', 'iri', 'ontology', 'distance', 'matched_name', 'kind'}, or None if the
        search found nothing (or nothing within max_distance)
    """
    docs = ols_candidates(name, ontology, rows=rows)
    scored = []
    for doc in docs:
        dist, rank, matched_name, kind = _score(name, doc, normalize, strip_mro_kind)
        if kinds is not None and kind not in kinds:
            continue
        scored.append((dist, rank, doc, matched_name, kind))
    if not scored:
        return None
    dist, _, doc, matched_name, kind = min(scored, key=lambda s: (s[0], s[1]))
    if max_distance is not None and dist > max_distance:
        logger.warning(f"Best OLS {ontology} match for {name!r} is {doc.get('label')!r} "
                       f"(distance {dist} > {max_distance}); rejecting.")
        return None
    return {'query': name, 'label': doc.get('label'), 'curie': doc.get('obo_id'), 'iri': doc.get('iri'),
            'ontology': doc.get('ontology_name', ontology), 'distance': dist, 'matched_name': matched_name,
            'kind': kind}


def mhc_query_variants(name: str) -> List[str]:
    """
    Spellings of an MHC name to search OLS for, in order. OLS finds nothing at all for some valid spellings
    ('H-2Kb' returns no results, where MRO's own 'H2-Kb' does), so murine names are also tried in MRO's form.
    """
    variants = [name]
    plain = ''.join(SUPERSCRIPT_MAP.get(c, c) for c in name).replace('^', '').strip()
    murine = re.sub(r'^h-?2-?', 'H2-', plain, flags=re.IGNORECASE)
    # four-digit alleles without the colon (DRB1*0401, A*0201) and bare human loci without the HLA prefix: MRO
    # labels have 'HLA-DRB1*04:01' and OLS finds nothing for the other spellings
    colon = re.sub(r'(\*\d{2})(\d{2})(?!\d)', r'\1:\2', plain)
    colon = re.sub(r'(\*\d{2}:\d{2})(\d{2})(?!\d)', r'\1:\2', colon)
    prefixed = re.sub(r'^(?=(?:[ABCEFG]|D[PQR][AB]?\d?)\*?\d)', 'HLA-', colon, flags=re.IGNORECASE) \
        if not re.match(r'^(HLA|H-?2|[A-Z]{2,4}-)', colon, flags=re.IGNORECASE) else colon
    for variant in (plain, murine, colon, prefixed):
        if variant not in variants:
            variants.append(variant)
    return variants


def standardize_mhc_name_ols(name: str, rows: int = 20, max_distance: Optional[int] = 0,
                             kinds: Optional[Sequence[str]] = None) -> Optional[Dict]:
    """
    Standardize a putative MHC molecule name against MRO via OLS, as an alternative to the packaged synonym
    dictionary (see mhc.standardize_mhc_name). Names are compared with MHC normalization, so e.g. 'H-2Kᵇ'
    matches the MRO term 'H2-Kb chain'.

    :param name: putative MHC molecule name, e.g. 'HLA-A*02:01' or 'H-2Kb'
    :param rows: maximum number of candidates to consider
    :param max_distance: reject the best match if its edit distance exceeds this; the default of 0 accepts only
        exact matches (after normalization), None accepts any match
    :param kinds: restrict matches to these MRO entity kinds, e.g. ('protein complex',) for MHC molecules
    :return: the matched term (see best_ols_match), with 'kind' saying whether it is a chain, protein complex,
        serotype etc., or None if no term matched
    """
    for variant in mhc_query_variants(name):
        match = best_ols_match(variant, MRO_ONTOLOGY, normalize=standardize_mhc_string, strip_mro_kind=True,
                               rows=rows, max_distance=max_distance, kinds=kinds)
        if match is not None:
            return {**match, 'query': name}
    return None


def _normalize_organism(name: str) -> str:
    return re.sub(r'["\'*]', '', name).strip().lower()


def standardize_organism_name_ols(name: str, rows: int = 20,
                                  max_distance: Optional[int] = None) -> Optional[Dict]:
    """
    Standardize a putative organism name against NCBITaxon via OLS, as an alternative to the NCBI E-utilities
    lookup (see taxonomy.species_conversion). Matching is synonym-aware, so 'mouse' and 'SARS-CoV-2' resolve to
    'Mus musculus' and 'Severe acute respiratory syndrome coronavirus 2'.

    :param name: putative organism name, e.g. 'Homo sapiens', 'mouse', 'SARS-CoV-2'
    :param rows: maximum number of candidates to consider
    :param max_distance: reject the best match if its edit distance exceeds this; None accepts any match
    :return: the matched term (see best_ols_match) plus 'taxid' from its NCBITaxon curie, or None if no term
        matched
    """
    match = best_ols_match(name, NCBITAXON_ONTOLOGY, normalize=_normalize_organism, rows=rows,
                           max_distance=max_distance)
    if match is None:
        return None
    curie = match.get('curie') or ''
    taxid = int(curie.split(':')[1]) if ':' in curie and curie.split(':')[1].isdigit() else None
    return {**match, 'taxid': taxid}
