"""
Standardizing VLM-reported source organism names (see epitopes.get_source_organism) to NCBI Taxonomy entries,
via the NCBI E-utilities or, with lookup='ols', the NCBITaxon ontology through the Ontology Lookup Service
(see ols.py), with the VLM cleaning up names the lookup doesn't recognize.
"""
import logging
import os
import re
import time
from functools import cache
from typing import Dict, Iterable, Optional

import requests
from Levenshtein import distance
from openai import OpenAI

from .config import DEFAULT_LOOKUP, DEFAULT_MODEL, LOOKUPS, OLS_LOOKUP
from .llm import query_lm

logger = logging.getLogger(__name__)

EUTILS_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# NCBI allows 3 E-utilities requests/second, or 10 with an API key (set NCBI_API_KEY).
NCBI_API_KEY = os.environ.get('NCBI_API_KEY')
MIN_REQUEST_INTERVAL = 0.11 if NCBI_API_KEY else 0.34
_last_request = 0.0

# Names with more words than this are cleaned by the VLM before the NCBI lookup is tried.
MAX_DIRECT_LOOKUP_WORDS = 5

CLEANER_PROMPT = ('You are a data cleaner and your role is to convert an output from a lesser language model to a '
                  'user-defined output format.')
CLEANER_QUERY = ("The following is the output from a previous language model:\n{vlm_output}\n"
                 "The output must be converted to a recognizable species name, with no additional text or characters. "
                 "Where provided, binomial species names are preferrable but common names (e.g. human or mouse) are "
                 "allowed.\n"
                 "Respond ONLY with the species name in the text. Do not use acronyms. Do not convert to Latin.")


# Server errors, rate limiting and connection problems are retried this many times, with this backoff (s).
EUTILS_RETRIES = 5
EUTILS_BACKOFF = (2, 5, 15, 30, 60)


def _eutils_get(endpoint: str, params: Dict, timeout: int) -> Dict:
    """
    GET an E-utilities endpoint as JSON, spacing requests to stay under NCBI's rate limit. Server errors (5xx),
    rate limiting (429) and connection errors are retried with backoff; if NCBI is still unavailable after
    EUTILS_RETRIES attempts, a warning is logged and {} is returned (so the lookup finds nothing) rather than
    failing the whole paper.
    """
    global _last_request
    if NCBI_API_KEY:
        params = {**params, 'api_key': NCBI_API_KEY}
    for attempt in range(EUTILS_RETRIES + 1):
        time.sleep(max(0.0, _last_request + MIN_REQUEST_INTERVAL - time.monotonic()))
        try:
            response = requests.get(f"{EUTILS_URL}/{endpoint}", params={**params, 'retmode': 'json'},
                                    timeout=timeout)
            _last_request = time.monotonic()
            if response.status_code == 429 or response.status_code >= 500:
                raise requests.HTTPError(f"{response.status_code} {response.reason}", response=response)
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError, ValueError) as e:
            _last_request = time.monotonic()
            status = getattr(getattr(e, 'response', None), 'status_code', None)
            if isinstance(e, requests.HTTPError) and status is not None and status < 500 and status != 429:
                raise
            if attempt == EUTILS_RETRIES:
                logger.warning(f"NCBI E-utilities unavailable after {attempt + 1} attempts ({e}); "
                               f"treating {params.get('term') or params.get('id')!r} as not found")
                return {}
            logger.warning(f"NCBI E-utilities request failed (attempt {attempt + 1}/{EUTILS_RETRIES + 1}): {e}; "
                           f"retrying in {EUTILS_BACKOFF[attempt]}s")
            time.sleep(EUTILS_BACKOFF[attempt])
    return {}


@cache
def ncbi_lookup(name: str, timeout: int = 30) -> Optional[Dict]:
    """
    NCBI Taxonomy summary (with 'taxid', 'scientificname', 'commonname', ...) of the top search hit for an
    organism name, or None if there is no hit.
    """
    search = _eutils_get("esearch.fcgi", {"db": "taxonomy", "term": name}, timeout)
    ids = search.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return None
    return _eutils_get("esummary.fcgi", {"db": "taxonomy", "id": ids[0]}, timeout).get("result", {}).get(ids[0])


def standardize_species_name(name: str) -> str:
    """Lowercase an organism name and drop quotes and asterisks."""
    return re.sub(r'["\'*]', '', name).strip().lower()


def convert_to_species_names(vlm_output: str, client: OpenAI, model: str = DEFAULT_MODEL) -> str:
    """Ask the VLM to rewrite a source organism response as just a species name ('' if the query failed)."""
    messages = [{'role': 'system', 'content': CLEANER_PROMPT},
                {'role': 'user', 'content': [{'type': 'text', 'text': CLEANER_QUERY.format(vlm_output=vlm_output)}]}]
    response, _, _ = query_lm(client, messages, model=model)
    if not isinstance(response, str) or response.startswith('[') and 'ERROR' in response:
        return ''
    return response


def _ols_conversion(name: str) -> Optional[Dict]:
    """A name's NCBITaxon entry via OLS, in the same shape as an ncbi_lookup result."""
    from .ols import standardize_organism_name_ols

    match = standardize_organism_name_ols(name)
    if match is None or match.get('taxid') is None:
        return None
    label = match['label'] or ''
    matched = match.get('matched_name') or label
    # OLS does not mark which of a term's names are common names, so a hit on anything but the label is
    # reported as a synonym.
    return {'taxid': match['taxid'], 'scientificname': label,
            'commonname': '' if matched == label else matched, 'curie': match['curie']}


def standardize_organisms(responses: Iterable[Optional[str]], client: OpenAI, model: str = DEFAULT_MODEL,
                          lookup: str = DEFAULT_LOOKUP, cache: Optional[Dict[str, Optional[Dict]]] = None,
                          use_vlm: bool = True) -> Dict[str, Optional[Dict]]:
    """
    Resolve a collection of raw source organism responses (e.g. the 'organism_id' entries of peptide tables made
    with standardize_organisms=False) to NCBI Taxonomy, one species_conversion per distinct name: the post-hoc
    counterpart of looking each peptide up as it is answered. A run of 100,000 peptide rows typically has ~1,000
    distinct names.

    :param responses: raw responses; None and non-strings are ignored
    :param client: openai client, for species_conversion's VLM cleaner
    :param model: model name
    :param lookup: see species_conversion
    :param cache: name -> taxonomy dict (or None if unresolved) from earlier calls, keyed by
        standardize_species_name(response); updated in place, so it can be persisted (it is JSON-serializable)
    :param use_vlm: if False, names the direct lookup doesn't recognize are left unresolved (None) instead of being
        cleaned up by the VLM, so no model server is needed
    :return: standardize_species_name(response) -> taxonomy dict or None, for every distinct response
    """
    cache = cache if cache is not None else {}
    for response in responses:
        if not isinstance(response, str):
            continue
        name = standardize_species_name(response)
        if name in cache:
            continue
        if use_vlm:
            cache[name] = species_conversion(name, client, model, lookup=lookup)
        else:
            resolve = _ols_conversion if lookup == OLS_LOOKUP else ncbi_lookup
            ncbi_result = resolve(name) if name and name != 'none' \
                and len(name.split(' ')) <= MAX_DIRECT_LOOKUP_WORDS else None
            cache[name] = _taxonomy_entry(ncbi_result, name, lookup) if ncbi_result else None
    return cache


def _taxonomy_entry(ncbi_result: Dict, name: str, lookup: str) -> Dict:
    """species_conversion's result dict for a resolved name."""
    sciname = ncbi_result.get('scientificname', '').lower()
    commonname = ncbi_result.get('commonname', '').lower()
    sciname_dist, commonname_dist = distance(sciname, name), distance(commonname, name)
    return {'taxid': ncbi_result['taxid'],
            'distance': min(sciname_dist, commonname_dist),
            'raw_output': name,
            'lookup': lookup,
            'name_type': 'scientific name' if sciname_dist < commonname_dist else 'common name',
            'scientific name': sciname,
            'common name': commonname}


def species_conversion(vlm_output: str, client: OpenAI, model: str = DEFAULT_MODEL,
                       lookup: str = DEFAULT_LOOKUP) -> Optional[Dict]:
    """
    Map a VLM source organism response to its NCBI Taxonomy entry. Short responses are looked up directly; long
    ones, and short ones the lookup doesn't recognize, are first cleaned up by the VLM (convert_to_species_names).

    :param vlm_output: source organism response, e.g. from get_source_organism
    :param client: openai client
    :param model: model name
    :param lookup: 'default' to resolve names with the NCBI E-utilities (ncbi_lookup), 'ols' to resolve them
        against NCBITaxon via the Ontology Lookup Service (ols.standardize_organism_name_ols)
    :return: {'taxid', 'distance', 'raw_output', 'name_type', 'scientific name', 'common name', 'lookup'}, where
        distance is the edit distance between the (cleaned) response and whichever of the scientific/common
        names is closer (name_type), or None if the response is 'None' or no taxonomy entry is found
    """
    if lookup not in LOOKUPS:
        raise ValueError(f"lookup must be one of {LOOKUPS}, not {lookup!r}")
    resolve = _ols_conversion if lookup == OLS_LOOKUP else ncbi_lookup
    vlm_output = standardize_species_name(vlm_output)
    if not vlm_output or vlm_output == 'none':
        return None
    ncbi_result = resolve(vlm_output) if len(vlm_output.split(' ')) <= MAX_DIRECT_LOOKUP_WORDS else None
    if ncbi_result is None:
        vlm_output = standardize_species_name(convert_to_species_names(vlm_output, client, model))
        ncbi_result = resolve(vlm_output) if vlm_output else None
        if ncbi_result is None:
            return None
    return _taxonomy_entry(ncbi_result, vlm_output, lookup)
