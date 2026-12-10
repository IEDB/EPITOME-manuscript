"""
Querying an OpenAI-compatible (vLLM-served) VLM, and parsing its responses.
"""
import ast
import json
import logging
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from openai import APITimeoutError, OpenAI

from .captions import section_type
from .config import DEFAULT_K_TOKENS, DEFAULT_MODEL, SYSTEM_PROMPT
from .images import encode_image, encode_image_for_vlm, pad_image_to_64

logger = logging.getLogger(__name__)


def check_client(client: OpenAI, model: Optional[str] = None) -> bool:
    """
    Check whether an OpenAI-compatible client (e.g. a local vLLM server) is reachable and serving.
    If `model` is given, also check that it's one of the models being served.
    """
    try:
        response = client.with_raw_response.models.list()
        print(f"HTTP {response.status_code}")
        if response.status_code != 200:
            return False
        if model is None:
            return True
        available = [m.id for m in response.parse().data]
        if model not in available:
            print(f"Model {model!r} not found. Available: {available}")
            return False
        return True
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print(f"HTTP {status}" if status else f"Connection failed: {exc}")
        return False


def evaluate_expression(text: str):
    """
    Parse a VLM response as a Python literal (e.g. "['SIINFEKL']"). None if it isn't one.
    """
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError, TypeError):
        return None


def as_list(value) -> list:
    """The parsed VLM response as a list of candidates; empty if it isn't a non-string iterable."""
    if isinstance(value, Iterable) and not isinstance(value, (str, dict)):
        return list(value)
    return []


def validate_response(json_string: str, expected_fields: List) -> List[dict]:
    """
    Parse a JSON VLM response (an object or list of objects), checking every object has the expected fields.

    :param json_string: VLM output
    :param expected_fields: fields every object must contain
    :raises ValueError: if the response isn't a list of objects with the expected fields
    """
    parsed = json.loads(json_string)
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        raise ValueError('Expecting a list.')
    for value in parsed:
        missing_keys = set(expected_fields).difference(value.keys())
        if missing_keys:
            raise ValueError(f'Missing {", ".join(missing_keys)} in output.')
    return parsed


def image_content(image_path) -> dict:
    """Chat message content part for an image."""
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(image_path)}"}}


def media_context(items: List[Dict], pad_to_64: bool = False) -> List[dict]:
    """
    Chat message content for tables/figures: each image followed by its caption and footnotes. Repeated image
    paths are included once.

    :param items: dicts with 'image_path', 'captions' and 'footnotes'
    :param pad_to_64: whether to pad images to dimensions that are multiples of 64
    """
    context = []
    seen_paths = set()
    for item in items:
        image_path = item['image_path']
        if image_path in seen_paths:
            continue
        seen_paths.add(image_path)
        if pad_to_64:
            image_path = pad_image_to_64(image_path)
        caption = ' '.join(item['captions'] + item['footnotes'])
        context.append(image_content(image_path))
        context.append({'type': 'text', 'text': f'The above image has caption: {caption}'})
    return context


def create_multimodal_context(sources: Dict, pad_to_64: bool = False) -> List[dict]:
    """
    Chat message content for all tables and figures an entity was found in.

    :param sources: an entity's occurrences, with 'Tables' and 'Images' lists
    :param pad_to_64: whether to pad images to dimensions that are multiples of 64
    """
    return media_context(sources.get('Tables', []) + sources.get('Images', []), pad_to_64=pad_to_64)


def _section_keys(sections: Sequence[str]) -> set:
    return {(section_type(s) or s).strip().lower() for s in sections}


def select_sections(visual_index: Dict, sections: Optional[Sequence[str]] = None,
                    exclude_sections: Optional[Sequence[str]] = None) -> str:
    """
    Text of the chosen sections of an extracted paper, in document order: those in sections (all of them if
    None), minus those in exclude_sections. Section names are matched case-insensitively against the section types
    assigned at extraction (e.g. 'Results', 'Materials and Methods', 'Title and Authors'), and header aliases are
    accepted (e.g. 'methods'). If none of the chosen sections were found, all sections are used instead (minus
    excluded ones), with a warning.

    :param visual_index: extracted document dict (see ingestion.py)
    :param sections: section names to include
    :param exclude_sections: section names to leave out
    """
    if sections is None and not exclude_sections:
        return visual_index['Full text']
    labelled = [(text, (header or '').strip().lower())
                for (text, _, _), header in zip(visual_index['Text sections'], visual_index['Text section Headers'])]
    if sections is not None:
        wanted = _section_keys(sections)
        chosen = [(text, header) for text, header in labelled if header in wanted]
        if not chosen:
            found = sorted({h for h in visual_index['Text section Headers'] if h})
            logger.warning(f"None of sections {list(sections)} found (paper has {found}); using all sections.")
            chosen = labelled
        labelled = chosen
    excluded = _section_keys(exclude_sections or [])
    return ' '.join(text for text, header in labelled if header not in excluded)


def create_prompt_peptide(peptide: str, multimodal_context: List[dict], paper: Union[str, Dict], formatted_query: str,
                          prompt: str = SYSTEM_PROMPT, shortnames: Optional[str] = None,
                          sections: Optional[Sequence[str]] = None,
                          exclude_sections: Optional[Sequence[str]] = None, text_first: bool = False) -> List[Dict]:
    """
    Chat messages asking a peptide-specific question, given text from the paper and the tables/figures the
    peptide was found in.

    With text_first, the paper text comes before the peptide instead of after it, so the (long, identical) text is
    a shared prefix of every peptide's prompt for the same paper and an inference server with prefix caching only
    has to prefill it once per paper. The content is otherwise the same.

    :param peptide: epitope linear sequence of peptide
    :param multimodal_context: context created by create_multimodal_context
    :param paper: extracted document dict (see ingestion.py), or text to use as-is
    :param formatted_query: user prompt
    :param prompt: system prompt
    :param shortnames: shortname string (how the peptide is referred to in the paper), if known
    :param sections: sections of the paper to include (see select_sections), all of it if None
    :param exclude_sections: sections of the paper to leave out (see select_sections)
        (selecting or excluding sections needs paper to be the extracted document dict)
    :param text_first: put the paper text before the peptide (see above)
    """
    if isinstance(paper, str):
        if sections is not None or exclude_sections:
            raise ValueError("Selecting sections needs the extracted document dict, not a text string.")
        text = paper
    else:
        text = select_sections(paper, sections, exclude_sections)
    if sections:
        excluded = _section_keys(exclude_sections or [])
        kept = [s for s in sections if not _section_keys([s]) & excluded]
        text_label = f"the {', '.join(kept)} section(s) extracted"
    elif exclude_sections:
        text_label = f"the extracted text (excluding the {', '.join(exclude_sections)} section(s))"
    else:
        text_label = "the extracted text"
    shortname_text = (f", and corresponding shortname(s) {shortnames} "
                      f"(shortnames are usually how the peptide is referred to in papers)") if shortnames else ''
    if text_first:
        content = [{'type': 'text', 'text': f"The following is {text_label} from the paper: '{text}'. "},
                   {'type': 'text', 'text': f"Given the peptide linear sequence {peptide}{shortname_text}, the text "
                                            f"above, as well as the following extracted tables and figures: "}]
    else:
        content = [{'type': 'text', 'text': f"Given the peptide linear sequence {peptide}{shortname_text}, {text_label} "
                                            f"from the paper: '{text}', as well as the following extracted "
                                            f"tables and figures: "}]
    content.extend(multimodal_context)
    content.append({'type': 'text', 'text': formatted_query})
    return [{"role": "system", "content": prompt}, {'role': 'user', 'content': content}]


def query_vlm(image_path: Optional[str], prompt: str, query: str, client: OpenAI, model: str = DEFAULT_MODEL,
              pad_64: bool = False, logprobs: bool = True,
              k_tokens: int = DEFAULT_K_TOKENS) -> Tuple[str, Optional[float], Optional[List[Tuple[str, float]]]]:
    """
    Query the VLM with a question about a single table/figure, or text only if image_path is None. A CSV table
    is sent as text.

    :param image_path: path to image or CSV table, or None
    :param prompt: system prompt
    :param query: user prompt
    :param client: openai client
    :param model: model name
    :param pad_64: whether to pad the image to dimensions that are multiples of 64
    :param logprobs: whether to request logprobs and return a confidence and token logprobs
    :param k_tokens: number of least confident tokens the confidence averages over
    :return: (raw response, confidence, tokens), where confidence is get_logprobs_lowest_k of the response and
        tokens its (token, logprob) pairs; both None without logprobs. The response is "None" if the request
        failed or the image was skipped.
    """
    content = [{'type': 'text', 'text': query}]
    if image_path:
        image_path = str(image_path)
        # docling renders some .xlsx regions it can't parse as a clean table into a "picture" PNG instead -
        # dense spreadsheet-cell screenshots, not genuine figures. Sending one as an image crashed the vLLM
        # backend mid-batch on 2026-09-15 (two straight 500s on a paper with an 8-sheet supplementary .xlsx),
        # so don't query these as images: the real table data from the same file is captured separately as
        # CSV, and a peptide in the picture can still be found from caption/footnote/OCR text.
        if '_xlsx-picture' in image_path:
            return "None", None, None
        if image_path.endswith('.csv'):
            content.append({"type": "text", "text": Path(image_path).read_text(encoding="utf-8")})
        else:
            if pad_64:
                image_path = pad_image_to_64(image_path)
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encode_image_for_vlm(image_path)}"}})

    messages = [{"role": "system", "content": prompt}, {'role': 'user', 'content': content}]
    try:
        response = client.chat.completions.create(model=model, messages=messages, logprobs=logprobs)
    except Exception as e:
        logger.warning(f"VLM query failed for {image_path}: {e}")
        return "None", None, None
    tokens = token_logprobs(response) if logprobs else None
    confidence = get_logprobs_lowest_k(tokens, k_tokens) if tokens else None
    return response.choices[0].message.content, confidence, tokens


def token_logprobs(response) -> List[Tuple[str, float]]:
    """
    (token, logprob) for each token of a chat completion requested with logprobs=True, skipping tokens
    without a logprob.
    """
    return [(entry.token, entry.logprob) for entry in response.choices[0].logprobs.content
            if entry.logprob is not None]


def get_logprobs(tokens: List[Tuple[str, float]]) -> float:
    """
    Confidence of a completion: exp(mean token logprob).

    :param tokens: (token, logprob) pairs, as returned by token_logprobs / query_lm
    """
    if not tokens:
        raise ValueError("No usable logprobs found.")
    return math.exp(sum(logprob for _, logprob in tokens) / len(tokens))


def get_logprobs_lowest_k(tokens: List[Tuple[str, float]], k: int = DEFAULT_K_TOKENS) -> float:
    """
    Confidence of a completion from its least confident tokens: the mean probability of the k
    lowest-probability tokens (all tokens if there are fewer than k).

    :param tokens: (token, logprob) pairs, as returned by token_logprobs / query_lm
    :param k: number of lowest-probability tokens to average
    """
    if not tokens:
        raise ValueError("No usable logprobs found.")
    lowest = sorted(logprob for _, logprob in tokens)[:k]
    return sum(math.exp(logprob) for logprob in lowest) / len(lowest)


def query_lm(client: OpenAI, messages: List[Dict], model: str = DEFAULT_MODEL, max_retries: int = 3,
             parsing_func: Callable = lambda x: x, parsing_func_args: Optional[dict] = None,
             extra_args: Optional[dict] = None, logprobs: bool = False,
             k_tokens: int = DEFAULT_K_TOKENS) -> Tuple[Any, Optional[float], Optional[List[Tuple[str, float]]]]:
    """
    Query the model, retrying on timeouts and on responses parsing_func rejects.

    :param client: openai client
    :param messages: chat messages passed directly to the model
    :param model: model name
    :param max_retries: number of attempts before giving up
    :param parsing_func: function to parse/validate the response text; raising rejects the response
    :param parsing_func_args: additional arguments for parsing_func
    :param extra_args: additional arguments for the chat completion
    :param logprobs: whether to request logprobs and return a confidence and token logprobs
    :param k_tokens: number of least confident tokens the confidence averages over
    :return: (parsed response, confidence, tokens), where confidence is get_logprobs_lowest_k of the response and
        tokens its (token, logprob) pairs for post-processing (e.g. get_logprobs); both None without logprobs.
        After max_retries failures the parsed response is an error string starting with "[PARSE ERROR" or
        "[API ERROR".
    """
    parsing_func_args = parsing_func_args or {}
    extra_args = extra_args or {}
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(model=model, messages=messages, logprobs=logprobs, **extra_args)
        except APITimeoutError as e:
            logger.warning(f"Query failed (attempt {attempt}/{max_retries}): {e}")
            if attempt == max_retries:
                return '[API ERROR]: Timeout', None, None
            continue

        tokens = token_logprobs(response) if logprobs else None
        confidence = get_logprobs_lowest_k(tokens, k_tokens) if tokens else None
        text = response.choices[0].message.content
        try:
            return parsing_func(text, **parsing_func_args), confidence, tokens
        except Exception as parse_err:
            logger.warning(f"Parsing failed (attempt {attempt}/{max_retries}): {parse_err}")
            if attempt == max_retries:
                return f'[PARSE ERROR after {max_retries} attempts]: {parse_err}: {text}', confidence, tokens
    return '[ERROR]: no attempts made', None, None
