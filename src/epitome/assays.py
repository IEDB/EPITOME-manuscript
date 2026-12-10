"""
Assay extraction from a paper's tables and figures: finding reported assay results
(identify_assays), then classifying each into a specific assay type (get_assay_types).
"""
from typing import Dict, List

from openai import OpenAI

from .config import DEFAULT_K_TOKENS, DEFAULT_MODEL, QUERIES, SYSTEM_PROMPT
from .llm import image_content, query_lm, validate_response

RESPONSE_FIELDS = ['AssayResponse', 'Unit', 'Justification']
TYPE_FIELDS = ['AssayType', 'AssayTypeJustification']


def _element_caption(element: Dict) -> str:
    return ' '.join(element.get('captions', []) + element.get('footnotes', []))


def _element_messages(element: Dict, query: str, prompt: str, extra_text: str = '') -> List[Dict]:
    """Chat messages asking `query` about one table/figure, with its image, caption, and any extra_text."""
    content = [image_content(element['image_path']),
              {'type': 'text', 'text': f'The above image has caption: {_element_caption(element)}'}]
    if extra_text:
        content.append({'type': 'text', 'text': extra_text})
    content.append({'type': 'text', 'text': query})
    return [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': content}]


def identify_assays(visual_index: Dict, client: OpenAI, model: str = DEFAULT_MODEL,
                    prompt: str = SYSTEM_PROMPT,
                    query: str = QUERIES['assay_response']['instruction']) -> Dict[str, List[Dict]]:
    """
    Find experimental assay results reported in a paper's tables and figures.

    :param visual_index: extracted document dict (see ingestion.py)
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param query: user prompt asking whether a table/figure reports an assay result
    :return: image_path -> list of {'AssayResponse', 'Unit', 'Justification'}, one entry per
        table/figure that reported at least one assay result
    """
    assays = {}
    for element in visual_index.get('Tables', []) + visual_index.get('Images', []):
        messages = _element_messages(element, query, prompt)
        response, _, _ = query_lm(client, messages, model=model,
                               extra_args={'response_format': {'type': 'json_object'}},
                               parsing_func=validate_response,
                               parsing_func_args={'expected_fields': RESPONSE_FIELDS})
        if isinstance(response, list):
            assays[element['image_path']] = response
    return assays


def _type_query(assay: Dict) -> str:
    """User prompt asking for the specific assay type of one already-identified assay result."""
    assay_response, assay_units = assay['AssayResponse'], assay['Unit']
    preamble = (f'Given an extracted assay description including response: {assay_response}, '
               f'and units: {assay_units}, ')
    if assay_response == '3DSTRUCTURE':
        return preamble + QUERIES['assay_type_3D']['instruction']

    allowed_values = QUERIES['assay_type']['allowed_values'][assay_response]
    descriptions = QUERIES['assay_type']['descriptions'][assay_response]
    return (preamble + QUERIES['assay_type']['instruction']
           + '\n'.join(descriptions) + '\n'
           + 'Choose only from this list according to the descriptions:\n' + '\n'.join(allowed_values) + '\n'
           + "'''Example output'''\n" + allowed_values[0] + "\n'''")


def get_assay_types(assays: Dict[str, List[Dict]], visual_index: Dict, client: OpenAI,
                    model: str = DEFAULT_MODEL, prompt: str = SYSTEM_PROMPT, full_text: str = '',
                    k_tokens: int = DEFAULT_K_TOKENS) -> Dict[str, List[Dict]]:
    """
    Classify the specific assay type (e.g. 'binding assay', 'cellular MHC/competitive/fluorescence')
    of each assay result found by identify_assays, given its reported response and unit.

    :param assays: image_path -> list of assay dicts, as returned by identify_assays
    :param visual_index: extracted document dict (see ingestion.py), used to look up table/figure elements
    :param client: openai client
    :param model: model name
    :param prompt: system prompt
    :param full_text: full paper text, added as extra context if given
    :param k_tokens: number of least confident tokens the AssayType_logprob confidence averages over
    :return: assays, with 'AssayType', 'AssayTypeJustification' and 'AssayType_logprob' added to each
        assay result with a recognized AssayResponse
    """
    elements_by_path = {element['image_path']: element
                       for element in visual_index.get('Tables', []) + visual_index.get('Images', [])}
    allowed_responses = QUERIES['assay_response']['allowed_values']
    extra_text = f'And with the full context of the paper: {full_text}' if full_text else ''

    for image_path, image_assays in assays.items():
        element = elements_by_path.get(image_path)
        if element is None:
            continue
        for assay in image_assays:
            if assay.get('AssayResponse') not in allowed_responses:
                continue
            messages = _element_messages(element, _type_query(assay), prompt, extra_text=extra_text)
            response, confidence, _ = query_lm(client, messages, model=model, logprobs=True, k_tokens=k_tokens,
                                            extra_args={'response_format': {'type': 'json_object'}},
                                            parsing_func=validate_response,
                                            parsing_func_args={'expected_fields': TYPE_FIELDS})
            if isinstance(response, list) and response:
                assay.update(response[0])
                assay['AssayType_logprob'] = confidence

    return assays
