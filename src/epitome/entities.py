"""
Finding entities (peptides, MHC molecules) in an extracted paper (see ingestion.py), and verifying them.

identify_peptides / identify_hla return a dict keyed on entity, each value listing where it occurs:

    {
        'Texts':  [{'text', 'page_no', 'bbox', 'mode'}, ...],
        'Tables': [{'image_path', 'captions', 'footnotes', 'mode', 'location', 'table_no'}, ...],
        'Images': [{'image_path', 'captions', 'footnotes', 'mode', 'location', 'image_no'}, ...],
    }

where mode is how the entity was found: 'regex' (a body text passage, a table's cell text, a figure's
caption/footnotes, or OCR of a figure - these last entries have the OCR 'text', 'page_no' and 'bbox' in place of
'location') or 'VLM' (the VLM read it from the table/figure).

'VLM' entries also carry the VLM response's 'confidence' (mean probability of its k_tokens least confident
tokens) and 'token_logprobs' ((token, logprob) pairs, e.g. for get_logprobs); these are for the whole response,
so shared by every entity read from that table/figure, and None if logprobs weren't returned.
"""
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

from openai import OpenAI

from .config import DEFAULT_K_TOKENS, DEFAULT_MODEL, QUERIES, SYSTEM_PROMPT
from .llm import as_list, create_multimodal_context, evaluate_expression, query_vlm
from .mhc import clean_hla_match, hla_regex
from .peptides import is_valid_peptide, peptide_regex

# Sections whose text isn't searched for entities.
SKIPPED_SECTIONS = ('Title and Authors', 'References')


def _empty_occurrences() -> Dict:
    return {'Texts': [], 'Tables': [], 'Images': []}


def identify_entities(visual_index: Dict, client: OpenAI, find_in_text: Callable[[str], List[str]],
                      clean_candidate: Callable[[str], Optional[str]], query: str, prompt: str = SYSTEM_PROMPT,
                      model: str = DEFAULT_MODEL, k_tokens: int = DEFAULT_K_TOKENS) -> Dict:
    """
    Find an entity type throughout an extracted paper: by regex over body text, table cells, figure
    captions and figure OCR, and by asking the VLM to read each table and figure.

    :param visual_index: extracted document dict (see ingestion.py)
    :param client: openai client
    :param find_in_text: returns the entities found in a piece of text
    :param clean_candidate: validates/normalizes an entity the VLM returned; falsy to reject it
    :param query: user prompt asking the VLM for a list of the entities in a table/figure
    :param prompt: system prompt
    :param model: model name
    :param k_tokens: number of least confident tokens a VLM response's confidence averages over
    :return: entity -> occurrences (see module docstring)
    """
    found = defaultdict(_empty_occurrences)

    def vlm_candidates(image_path) -> Tuple[set, dict]:
        """Entities the VLM reads from a table/figure, and the response's confidence and token logprobs."""
        response, confidence, tokens = query_vlm(image_path, prompt, query, client, model, k_tokens=k_tokens)
        cleaned = (clean_candidate(c) for c in as_list(evaluate_expression(response)) if isinstance(c, str))
        return {c for c in cleaned if c}, {'confidence': confidence, 'token_logprobs': tokens}

    for header_type, (text, page_no, bbox) in zip(visual_index['Text section Headers'],
                                                  visual_index['Text sections']):
        if header_type in SKIPPED_SECTIONS:
            continue
        for match in find_in_text(text):
            found[match]['Texts'].append({'text': text, 'page_no': page_no, 'bbox': bbox, 'mode': 'regex'})

    for table in visual_index['Tables']:
        entry = {
            'image_path': str(table['image_path']),
            'captions': table['captions'],
            'footnotes': table['footnotes'],
            'location': table['location'],
            'table_no': table['table_no'],
        }
        text_matches = {match for text in table['full_text'] for match in find_in_text(text)}
        for match in text_matches:
            found[match]['Tables'].append({**entry, 'mode': 'regex'})
        matches, vlm_info = vlm_candidates(table['image_path'])
        for match in matches:
            found[match]['Tables'].append({**entry, 'mode': 'VLM', **vlm_info})

    for figure in visual_index['Images']:
        captions, footnotes = figure['captions'], figure['footnotes']
        entry = {
            'image_path': str(figure['image_path']),
            'captions': captions,
            'footnotes': footnotes,
            'image_no': figure['image_no'],
        }
        for match in find_in_text(" ".join(captions + footnotes)):
            found[match]['Images'].append({**entry, 'mode': 'regex', 'location': figure['location']})
        matches, vlm_info = vlm_candidates(figure['image_path'])
        for match in matches:
            found[match]['Images'].append({**entry, 'mode': 'VLM', 'location': figure['location'], **vlm_info})
        for text, page_no, bbox in figure['text_sections']:
            for match in find_in_text(text):
                found[match]['Images'].append({**entry, 'mode': 'regex', 'text': text, 'page_no': page_no,
                                               'bbox': bbox})

    return dict(found)


def identify_peptides(visual_index: Dict, client: OpenAI, prompt: str = SYSTEM_PROMPT,
                      query: str = QUERIES['peptide_query']['instruction'], model: str = DEFAULT_MODEL,
                      k_tokens: int = DEFAULT_K_TOKENS) -> Dict:
    """
    Find candidate peptide epitope sequences throughout an extracted paper (see identify_entities).
    """
    return identify_entities(visual_index, client, peptide_regex,
                             lambda peptide: peptide if is_valid_peptide(peptide) else None,
                             query, prompt=prompt, model=model, k_tokens=k_tokens)


def identify_hla(visual_index: Dict, client: OpenAI, prompt: str = SYSTEM_PROMPT,
                 query: str = QUERIES['hla_query']['instruction'], model: str = DEFAULT_MODEL,
                 filter: bool = False, k_tokens: int = DEFAULT_K_TOKENS) -> Dict:
    """
    Find MHC molecule names throughout an extracted paper (see identify_entities).

    :param filter: whether to standardize names against the MHC synonym dictionary, dropping unknown ones
    """
    return identify_entities(visual_index, client, lambda text: hla_regex(text, filter=filter),
                             lambda name: clean_hla_match(name, filter=filter),
                             query, prompt=prompt, model=model, k_tokens=k_tokens)


def identify_entities_from_pages(pages: List, client: OpenAI, model: str = DEFAULT_MODEL,
                                 prompt: str = SYSTEM_PROMPT, filter_mhc: bool = False) -> List[Dict]:
    """
    Find peptides and MHC molecule names by sending each page image of a paper directly to the VLM (rather
    than per-table/per-figure, see identify_entities), then ask a peptide-specific query for each peptide
    found asking which MHC allele(s) present it.

    :param pages: page image paths, e.g. PublicationObject.pages
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param filter_mhc: whether to standardize MHC names against the synonym dictionary, dropping unknown ones
    :return: one dict per page: {'page', 'peptides', 'mhc_molecules', 'peptide_mhc'}, where peptide_mhc maps
        each peptide found on that page to the VLM's parsed answer for which MHC allele(s) present it
    """
    results = []
    for page in pages:
        peptide_response, _, _ = query_vlm(page, prompt, QUERIES['peptide_query']['instruction'], client, model)
        peptides = [p for p in as_list(evaluate_expression(peptide_response))
                   if isinstance(p, str) and is_valid_peptide(p)]

        mhc_response, _, _ = query_vlm(page, prompt, QUERIES['hla_query']['instruction'], client, model)
        mhc_molecules = [m for m in (clean_hla_match(m, filter=filter_mhc)
                                     for m in as_list(evaluate_expression(mhc_response)) if isinstance(m, str))
                         if m]

        peptide_mhc = {}
        for peptide in peptides:
            query = f"For the peptide sequence {peptide}: " + QUERIES['mhc_allele_name']['instruction']
            response, _, _ = query_vlm(page, prompt, query, client, model)
            peptide_mhc[peptide] = evaluate_expression(response)

        results.append({'page': page, 'peptides': peptides, 'mhc_molecules': mhc_molecules,
                        'peptide_mhc': peptide_mhc})

    return results


def _group_peptide_locations(peptide_table: Dict) -> List[Dict]:
    """Invert peptide_table (peptide -> {'Texts'/'Tables'/'Images': [...]})
    into one entry per distinct physical location in the paper - a text
    passage, a table, or a figure - each carrying every peptide flagged
    there plus references back to the exact occurrence dicts, so a whole
    location can be judged and rejected peptides removed as a unit."""
    groups: Dict[Tuple, Dict] = {}

    def get_group(kind, key, image_path, context_piece):
        group = groups.setdefault((kind, key), {
            'kind': kind, 'key': key, 'image_path': None,
            'context_parts': [], 'peptides': set(), 'entries': [],
        })
        if image_path and not group['image_path']:
            group['image_path'] = image_path
        if context_piece and context_piece not in group['context_parts']:
            group['context_parts'].append(context_piece)
        return group

    for peptide, occurrences in peptide_table.items():
        for entry in occurrences.get('Texts', []):
            group = get_group('text', entry['text'], None, entry['text'])
            group['peptides'].add(peptide)
            group['entries'].append((peptide, occurrences['Texts'], entry))

        for entry in occurrences.get('Tables', []):
            caption_text = ' '.join(entry.get('captions', []) + entry.get('footnotes', []))
            group = get_group('table', entry['table_no'], entry.get('image_path'), caption_text)
            group['peptides'].add(peptide)
            group['entries'].append((peptide, occurrences['Tables'], entry))

        for entry in occurrences.get('Images', []):
            caption_text = ' '.join(entry.get('captions', []) + entry.get('footnotes', []))
            if entry.get('text'):
                caption_text = (caption_text + ' ' + entry['text']).strip()
            group = get_group('image', entry['image_no'], entry.get('image_path'), caption_text)
            group['peptides'].add(peptide)
            group['entries'].append((peptide, occurrences['Images'], entry))

    return list(groups.values())


def judge_peptides_moe(peptide_table: Dict, full_text: str, client: OpenAI,
                       model: str, prompt: str = SYSTEM_PROMPT,
                       query_template: str = QUERIES['peptide_judge_query']['instruction'],
                       n_calls: int = 5, vote_threshold: int = 3) -> Dict:
    """
    Mixture-of-experts verification pass over an already-extracted
    peptide_table (as returned by identify_peptides). Loops by
    epitope LOCATION rather than by peptide: for every distinct text
    passage, table, or figure where one or more peptides were flagged, it
    asks the currently-served model `n_calls` independent times whether
    each flagged peptide is genuinely studied at that location (as opposed
    to merely mentioned, cited from elsewhere, or a spurious regex match),
    giving each call the full candidate peptide list, that location's
    content, the peptides flagged there, and the full paper text.

    A peptide occurrence survives only if at least `vote_threshold` of the
    `n_calls` votes confirm it; a peptide left with no surviving occurrences
    anywhere in the paper is dropped from peptide_table entirely.

    Mutates and returns peptide_table.
    """
    if not peptide_table:
        return peptide_table

    all_peptides = sorted(peptide_table.keys())

    for group in _group_peptide_locations(peptide_table):
        location_label = {
            'text': 'a body text passage',
            'table': f"table #{group['key']}",
            'image': f"figure #{group['key']}",
        }[group['kind']]

        query = query_template.format(
            all_peptides=all_peptides,
            location_label=location_label,
            location_peptides=sorted(group['peptides']),
            context='\n'.join(group['context_parts']) or '(no caption or text available for this location)',
            full_text=full_text,
        )

        votes = defaultdict(int)
        for _ in range(n_calls):
            response, _, _ = query_vlm(group['image_path'], prompt, query, client, model)
            for peptide in set(as_list(evaluate_expression(response))):
                if peptide in group['peptides']:
                    votes[peptide] += 1

        for peptide, container, entry in group['entries']:
            if votes[peptide] < vote_threshold:
                container.remove(entry)

    for peptide in list(peptide_table.keys()):
        if not any(peptide_table[peptide].values()):
            del peptide_table[peptide]

    return peptide_table


def _bbox_dict(bbox) -> dict:
    return {'l': bbox.l, 't': bbox.t, 'r': bbox.r, 'b': bbox.b} if bbox else {}


def create_hit_table_for_app(peptide_table: Dict) -> List[Dict]:
    """
    Per-peptide hits for the app: every text occurrence and each VLM table/figure occurrence with its page
    and bounding box, plus the multimodal context of the tables/figures it was found in.

    :param peptide_table: peptide -> occurrences, as returned by identify_peptides
    """
    hits = []
    for peptide, occurrences in peptide_table.items():
        hit_occurrences = []
        for text in occurrences.get('Texts', []):
            hit_occurrences.append({'text': text['text'], 'page': text['page_no'], 'bbox': _bbox_dict(text['bbox']),
                                    'mode': text['mode']})
        for image in occurrences.get('Images', []):
            if image['mode'] == 'VLM':
                for page_no, bbox in image['location']:
                    hit_occurrences.append({'page': page_no, 'bbox': _bbox_dict(bbox), 'mode': 'VLM', 'text': peptide})
        for table in occurrences.get('Tables', []):
            if table['mode'] == 'VLM':
                page_no, bbox = table['location']
                hit_occurrences.append({'mode': 'VLM', 'text': peptide, 'page': page_no, 'bbox': _bbox_dict(bbox)})
        hits.append({'label': peptide, 'occurrences': hit_occurrences,
                     'context': create_multimodal_context(occurrences)})
    return hits
