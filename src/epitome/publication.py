"""
PublicationObject: an extracted paper, the entities found in it, and its metadata, serialisable to JSON.
"""
import json
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from docling.document_converter import DocumentConverter

from .captions import get_caption_number, section_type
from .config import DEFAULT_K_TOKENS, SYSTEM_PROMPT
from .ingestion import build_converter, extract_document
from .llm import as_list, evaluate_expression, image_content, media_context, query_lm

METADATA_PROMPT = """
    Extract the paper title and abstract from this scientific paper page.
    Return ONLY valid JSON:
    {
    "title": string | null,
    "abstract": string | null,
    "authors": List[string]
    }

    Rules:
    - Do not infer the title from metadata.
    - Only return text visible on the page.
    - If the abstract continues onto the next page, include only the visible part unless another page is provided.
    - Preserve scientific terms exactly.
    """


def metadata_vlm_prompt(pages: list) -> list:
    """Chat messages asking for title, abstract and authors from page images."""
    content = [{'type': 'text', 'text': METADATA_PROMPT}] + [image_content(page) for page in pages]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {'role': 'user', 'content': content}]


def _with_number(element: dict) -> dict:
    """Add 'number' and 'object_type' ('Figure'/'Table') parsed from the element's captions, else footnotes."""
    for text in element['captions'] + element['footnotes']:
        number, object_type = get_caption_number(text)
        if number:
            return {**element, 'number': number, 'object_type': object_type}
    return {**element, 'number': False, 'object_type': False}


class PublicationObject:

    def __init__(self, output_path: Path):
        self.pages = []
        self.images = []
        self.tables = []
        self.texts = []
        self.section_types = []
        self.entities = {}
        self.full_text = ''
        self.filename = None
        self.metadata = None
        self.output_path = Path(output_path)
        self.output_path.mkdir(exist_ok=True, parents=True)

    def digest(self, path, converter: Optional[DocumentConverter] = None):
        """
        Extract text, tables, figures and page images from a paper (see ingestion.extract_document).

        :param path: paper to extract
        :param converter: docling converter, defaults to full-page Tesseract OCR
        """
        converter = converter or build_converter('tesseract_cli', {'force_full_page_ocr': True})
        conv_res = converter.convert(path)
        self.doc = conv_res.document
        self.filename = Path(conv_res.input.file).stem

        extracted = extract_document(conv_res, converter, self.output_path, self.filename)
        self.full_text = extracted['Full text']
        self.texts = extracted['Text sections']
        self.section_types = extracted['Text section Headers']
        self.tables = [_with_number(table) for table in extracted['Tables']]
        self.images = [_with_number(image) for image in extracted['Images']]
        self.pages = [self.output_path / f"{self.filename}_page_{page_no}.png"
                      for page_no, page in self.doc.pages.items() if page.image]

    @classmethod
    def from_extraction(cls, extraction: dict, output_path, filename: Optional[str] = None) -> "PublicationObject":
        """
        Wrap an already-extracted document dict (see ingestion.extract_elements_basic/_directory) in a
        PublicationObject, so e.g. publication.get('Results') works on it without re-running docling.

        :param extraction: extracted document dict
        :param output_path: directory the extraction's artifacts were written to (the same one passed
            to extract_elements_basic/_directory)
        :param filename: the extraction's doc_filename (extract_elements_directory's dict key, or the
            file stem for extract_elements_basic); if given, self.pages is populated by globbing for
            its page images under output_path
        """
        obj = cls(output_path=output_path)
        obj.filename = filename
        obj.full_text = extraction.get('Full text', '')
        obj.texts = extraction.get('Text sections', [])
        obj.section_types = extraction.get('Text section Headers', [])
        obj.tables = [_with_number(table) for table in extraction.get('Tables', [])]
        obj.images = [_with_number(image) for image in extraction.get('Images', [])]
        if filename:
            obj.pages = sorted(obj.output_path.glob(f"{filename}_page_*.png"))
        return obj

    def get(self, section: str, default: str = '', join: bool = True):
        """
        Retrieve body text belonging to a given section, e.g. publication.get('Methods').

        Section names are canonicalized the same way section headers are during extraction
        (see captions.section_type), so e.g. 'Methods' resolves to the 'Materials and Methods'
        bucket and 'Bibliography' resolves to 'References'.

        :param section: section name to retrieve, e.g. 'Methods', 'Results'
        :param default: value to return if the section was not found
        :param join: if True, return the section's text chunks joined into one string;
            if False, return the list of individual chunks
        """
        canonical = (section_type(section) or section).strip().lower()
        chunks = [
            text for (text, _, _), label in zip(self.texts, self.section_types)
            if label and label.strip().lower() == canonical
        ]
        if not chunks:
            return default
        return ' '.join(chunks) if join else chunks

    def get_title(self, client, model_name: str, first_n: int = 5, k_tokens: int = DEFAULT_K_TOKENS):
        """Ask the VLM for title, abstract and authors from the first pages."""
        output, confidence, _ = query_lm(client, metadata_vlm_prompt(self.pages[:first_n]), model=model_name,
                                      extra_args={'response_format': {'type': 'json_object'}},
                                      parsing_func=json.loads, k_tokens=k_tokens)
        if isinstance(output, dict):
            output['vlm_confidence'] = confidence
        self.metadata = output

    def _add_entity(self, entity_name: str, candidate: str, element_type: str, occurrence: dict):
        entities = self.entities.setdefault(entity_name, {})
        entities.setdefault(candidate, {'text': [], 'images': [], 'tables': []})[element_type].append(occurrence)

    @staticmethod
    def _element_occurrence(element: dict, text: str, mode: str) -> dict:
        return {'location': element['location'], 'text': text, 'mode': mode, 'number': element['number'],
                'object_type': element['object_type'], 'image_path': element['image_path']}

    def identify_entity_regex(self, entity_name: str, regex_function: Callable[[str], list]):
        """
        Find entities by regex over body text, table cell text, and figure OCR text.
        """
        for text, page_no, bbox in self.texts:
            for candidate in set(regex_function(text)):
                self._add_entity(entity_name, candidate, 'text',
                                 {'bbox': bbox, 'page_no': page_no, 'text': text, 'mode': 'ocr'})

        for element_type, elements in [('images', self.images), ('tables', self.tables)]:
            for element in elements:
                text = element['full_text']
                if isinstance(text, list):
                    text = '\n'.join(text)
                for candidate in set(regex_function(text)):
                    self._add_entity(entity_name, candidate, element_type,
                                     self._element_occurrence(element, text, 'ocr'))

    def identify_entity_vlm(self, entity_name: str, prompt: str, client, model_name: str,
                            other_args: Optional[dict] = None, k_tokens: int = DEFAULT_K_TOKENS):
        """
        Find entities by asking the VLM, with `prompt`, for a list of them in each figure and table.
        """
        other_args = other_args or {}
        for element_type, elements in [('images', self.images), ('tables', self.tables)]:
            for element in elements:
                messages = [{"role": "system", "content": SYSTEM_PROMPT},
                            {'role': 'user', 'content': [{'type': 'text', 'text': prompt}] + media_context([element])}]
                candidates, confidence, tokens = query_lm(client, messages, model=model_name, parsing_func=evaluate_expression,
                                                  k_tokens=k_tokens, **other_args)
                text = element['full_text']
                if isinstance(text, list):
                    text = '\n'.join(text)
                for candidate in set(as_list(candidates)):
                    self._add_entity(entity_name, candidate, element_type,
                                     {**self._element_occurrence(element, text, 'vlm'), 'confidence': confidence,
                                      'token_logprobs': tokens, 'model_name': model_name})

    def model_dump(self, include_doc: bool = False) -> dict:
        """Return the whole PublicationObject as a JSON-safe dump."""
        dump = {
            "filename": self.filename,
            "output_path": _make_json_safe(self.output_path),

            # raw extracted content
            "full_text": self.full_text,
            "texts": _make_json_safe(self.texts),
            "section_types": self.section_types,

            # page/image/table artefacts
            "pages": _make_json_safe(self.pages),
            "images": _make_json_safe(self.images),
            "tables": _make_json_safe(self.tables),

            # extracted metadata/entities
            "metadata": _make_json_safe(self.metadata),
            "entities": _make_json_safe(self.entities),

            # useful audit info
            "counts": {
                "pages": len(self.pages),
                "images": len(self.images),
                "tables": len(self.tables),
                "text_sections": len(self.texts),
                "entity_types": len(self.entities),
            },
        }

        # Optional: include Docling's own model dump if available
        if include_doc and hasattr(self, "doc"):
            dump["docling_document"] = _make_json_safe(self.doc)

        return dump

    def to_json_string(self, include_doc: bool = False, **kwargs) -> str:
        return json.dumps(self.model_dump(include_doc=include_doc), **kwargs)

    def save_json(self, include_doc: bool = False, **kwargs):
        """
        Save the PublicationObject as output_path/publication_object.json.

        :param include_doc: whether to include the full Docling document dump
        :param kwargs: passed to json.dump() (e.g. indent=2, sort_keys=True)
        """
        with (self.output_path / 'publication_object.json').open("w", encoding="utf-8") as f:
            json.dump(self.model_dump(include_doc=include_doc), f, **kwargs)

    @classmethod
    def model_validate(cls, data: dict):
        obj = cls(output_path=Path(data["output_path"]))
        obj.filename = data.get("filename")
        obj.full_text = data.get("full_text", "")
        obj.texts = data.get("texts", [])
        obj.section_types = data.get("section_types", [])
        obj.pages = [Path(p) for p in data.get("pages", [])]
        obj.images = data.get("images", [])
        obj.tables = data.get("tables", [])
        obj.metadata = data.get("metadata")
        obj.entities = data.get("entities", {})
        return obj

    @classmethod
    def from_json(cls, filename):
        with open(filename) as f:
            return cls.model_validate(json.load(f))


def _make_json_safe(obj):
    """
    Recursively convert Python objects into JSON-serialisable values.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(key): _make_json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_make_json_safe(item) for item in obj]
    # Pydantic models (incl. docling documents and bounding boxes)
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _make_json_safe(obj.model_dump())
    if hasattr(obj, "dict") and callable(obj.dict):
        return _make_json_safe(obj.dict())
    # Docling bounding boxes
    if all(hasattr(obj, attr) for attr in ("l", "t", "r", "b")):
        return {"l": obj.l, "t": obj.t, "r": obj.r, "b": obj.b}
    if hasattr(obj, "as_tuple") and callable(obj.as_tuple):
        return list(obj.as_tuple())
    if hasattr(obj, "__dict__"):
        return _make_json_safe(vars(obj))
    return str(obj)
