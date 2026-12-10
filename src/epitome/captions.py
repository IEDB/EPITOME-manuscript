"""
Locating and numbering captions/footnotes for docling tables and pictures, and classifying section headers.
"""
import math
import re
from typing import List, Optional, Sequence, Tuple

# Captions starting e.g. "Figure 2", "Figs. 3a", "Supplementary Fig. S1", "Table IV", "Supplemental Table S2b".
# The number is an optional "S" (supplementary), an arabic or roman numeral, and an optional panel letter.
FIGURE_PATTERN = re.compile(
    r"^(?:supp(?:lementary|lemental)?\.?\s+)?"   # optional "Supplementary"/"Supplemental" prefix
    r"fig(?:ure)?s?\.?\s*"                        # "figure"/"figures"/"fig"/"figs" (with optional period)
    r"(?P<num>s?[ivxl\d]+[a-z]?)"               # optional leading "S", roman/arabic num, optional letter suffix
    r"(?:\b|(?<=\d)(?=(?-i:[A-Z][a-z])))",      # then a word boundary, or a capitalised word run on after a digit ("Table 1Peptides")
    re.IGNORECASE,
)
TABLE_PATTERN = re.compile(
    r"^(?:supp(?:lementary|lemental)?\.?\s+)?"   # optional "Supplementary"/"Supplemental" prefix
    r"tables?\.?\s*"                              # "table"/"tables" (with optional period)
    r"(?P<num>s?[ivxl\d]+[a-z]?)"               # optional leading "S", roman/arabic num, optional letter suffix
    r"(?:\b|(?<=\d)(?=(?-i:[A-Z][a-z])))",      # then a word boundary, or a capitalised word run on after a digit ("Table 1Peptides")
    re.IGNORECASE,
)
NUMBER_PATTERN = re.compile(r"(?P<supplementary>s?)(?P<num>\d+|[ivxl]+)(?P<suffix>[a-z]?)", re.IGNORECASE)

# Normalised header text -> canonical section type (see section_type for the normalisation).
SECTION_TYPES = {
    'abstract': 'Abstract',
    'abstracts': 'Abstract',
    'author summary': 'Abstract',
    'summary': 'Summary',                      # the abstract when it precedes the body, see assign_section_types
    'introduction': 'Introduction',
    'background': 'Introduction',
    'results': 'Results',
    'result': 'Results',
    'results and discussion': 'Results and Discussion',
    'discussion': 'Discussion',
    'brief discussion': 'Discussion',
    'discussion and conclusion': 'Discussion',
    'discussion and conclusions': 'Discussion',
    'conclusion': 'Discussion',
    'conclusions': 'Discussion',
    'conclusions and limitations': 'Discussion',
    'methods': 'Materials and Methods',
    'materials and methods': 'Materials and Methods',
    'material and methods': 'Materials and Methods',
    'methods and materials': 'Materials and Methods',
    'experimental procedures': 'Materials and Methods',
    'experimental section': 'Materials and Methods',
    'star methods': 'Materials and Methods',
    'star + methods': 'Materials and Methods',
    'online methods': 'Materials and Methods',
    'on-line methods': 'Materials and Methods',
    'transparent methods': 'Materials and Methods',
    'method details': 'Materials and Methods',
    'experimental model and subject details': 'Materials and Methods',
    'patients and methods': 'Materials and Methods',
    'subjects and methods': 'Materials and Methods',
    'research design and methods': 'Materials and Methods',
    'computational methods': 'Materials and Methods',
    'acknowledgements': 'Acknowledgements',
    'acknowledgments': 'Acknowledgements',
    'references': 'References',
    'bibliography': 'References',
}

# Section types that hold the body of a paper (as opposed to the front matter, abstract and back matter).
BODY_SECTIONS = frozenset({'Introduction', 'Results', 'Results and Discussion', 'Materials and Methods', 'Discussion'})

# Leading section numbering: "1. ", "2.3 ", "3 | ", "iv. ", "a) ".
_HEADER_NUMBER = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[ivx]+\.|[a-z]\))\s*(?:[|.)\-–:]\s*)?")
_LETTER_SPACED = re.compile(r"(?:[a-z] )+[a-z]s?")              # "a b s t r a c t"
_DUPLICATED = re.compile(r"(.+?) \1")                            # "4. Discussion 4. Discussion"


def roman_to_int(s: str) -> int:
    roman = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    total = prev = 0
    for char in reversed(s.upper()):
        val = roman[char]
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total


def _parse_number(raw: str) -> Optional[str]:
    """
    Normalized figure/table number, e.g. 'S1' -> 'S1', 'iv' -> '4', '2B' -> '2b'. None if the numeral mixes
    roman and arabic digits.
    """
    match = NUMBER_PATTERN.fullmatch(raw)
    if not match:
        return None
    num = match.group('num')
    num = int(num) if num.isdigit() else roman_to_int(num)
    return f"{'S' if match.group('supplementary') else ''}{num}{match.group('suffix').lower()}"


def get_figure_number_from_caption(text: str) -> Optional[str]:
    match = FIGURE_PATTERN.match(text.strip())
    return _parse_number(match.group('num')) if match else None


def get_table_number_from_caption(text: str) -> Optional[str]:
    match = TABLE_PATTERN.match(text.strip())
    return _parse_number(match.group('num')) if match else None


def get_caption_number(caption: str) -> Tuple[Optional[str], Optional[str]]:
    """
    (number, 'Table' or 'Figure') for a caption starting with a table/figure reference, else (None, None).
    """
    table_no = get_table_number_from_caption(caption)
    if table_no:
        return table_no, 'Table'
    figure_no = get_figure_number_from_caption(caption)
    if figure_no:
        return figure_no, 'Figure'
    return None, None


def get_caption_label(caption: str) -> Optional[str]:
    """
    'Figure N' or 'Table N' (e.g. 'Table S2', 'Figure 3a') for a caption starting with a figure/table reference, else None.
    """
    number, kind = get_caption_number(caption)
    return f'{kind} {number}' if number else None


def assign_caption(captions: List[str], footnotes: List[str]):
    """
    Label for a table/figure from its captions and footnotes, e.g. 'Table 2', or 'Figure 1 OR Figure 2' if they
    disagree. False if none of them carry a figure/table number.
    """
    labels = {get_caption_label(text) for text in captions + footnotes} - {None}
    if not labels:
        return False
    return ' OR '.join(sorted(labels))


def normalize_header(text: str) -> str:
    """
    Header text reduced to a lookup key for SECTION_TYPES: lowercased, whitespace (including non-breaking spaces)
    collapsed, letter-spacing removed ("a b s t r a c t"), leading numbering ("2. ", "3 | ") and trailing
    punctuation dropped, "&" written as "and", and a header repeated twice ("4. Discussion 4. Discussion")
    reduced to one copy.
    """
    s = re.sub(r"\s+", " ", text.replace("\xa0", " ").strip().lower())
    repeated = _DUPLICATED.fullmatch(s)
    if repeated:
        s = repeated.group(1)
    if _LETTER_SPACED.fullmatch(s):
        s = s.replace(" ", "")
    s = _HEADER_NUMBER.sub("", s)
    s = re.sub(r"\s*[:.]+$", "", s).replace("&", "and")
    return re.sub(r"\s+", " ", s).strip()


def section_type(text: str) -> Optional[str]:
    """
    Canonical section type (e.g. 'Materials and Methods') for a section header, None if it isn't a recognised
    section. Numbering, spacing and common synonyms are tolerated: '2. Materials and methods', 'Experimental
    procedures' and 'STAR + METHODS' all resolve to 'Materials and Methods' (see normalize_header).
    """
    return SECTION_TYPES.get(normalize_header(text))


def assign_section_types(items: Sequence[Tuple[str, bool]]) -> List[str]:
    """
    Section type of every text item of a document, given (text, is_header) pairs in document order. The first
    header is taken to be the title ('Title and Authors'). A recognised header (see section_type) sets the type of
    the items that follow it; any other header leaves the current type unchanged. A 'Summary' header is the
    abstract ('Abstract') while no body section has been seen and a closing summary ('Summary') afterwards.
    Items before the first header get ''.
    """
    labels: List[str] = []
    current, seen_title, seen_body = '', False, False
    for text, is_header in items:
        if is_header:
            if not seen_title:
                new, seen_title = 'Title and Authors', True
            else:
                new = section_type(text)
                if new == 'Summary' and not seen_body:
                    new = 'Abstract'
            if new:
                current = new
                seen_body = seen_body or new in BODY_SECTIONS
        labels.append(current)
    return labels


def extract_texts_from_refs(refs, doc) -> List[str]:
    """Resolve cref-based text references (captions, footnotes) to their text."""
    texts = []
    for ref in refs:
        try:
            index = int(ref.cref.split("/")[-1])
            text = doc.texts[index].text.strip()
        except (IndexError, ValueError, AttributeError):
            continue
        if text:
            texts.append(text)
    return texts


def _first_bbox(item):
    if not item.prov or not hasattr(item.prov[0], 'bbox'):
        return None, None
    return item.prov[0].page_no, item.prov[0].bbox


def _center(bbox):
    return (bbox.l + bbox.r) / 2, (bbox.b + bbox.t) / 2


def _nearest_caption(item, doc, pattern: re.Pattern) -> Optional[str]:
    """
    Text on the same page as the item that starts with `pattern`, nearest to it by distance between centres.
    """
    page_no, bbox = _first_bbox(item)
    if bbox is None:
        return None
    item_x, item_y = _center(bbox)

    candidates = []
    for text_item in doc.texts:
        text = text_item.text.strip()
        if not pattern.match(text):
            continue
        text_page, text_bbox = _first_bbox(text_item)
        if text_page != page_no or text_bbox is None:
            continue
        text_x, text_y = _center(text_bbox)
        candidates.append((math.hypot(text_x - item_x, text_y - item_y), text))

    return min(candidates, key=lambda c: c[0])[1] if candidates else None


def find_caption_for_figure(picture_item, doc) -> Optional[str]:
    """Nearest 'Figure N' caption on the picture's page."""
    return _nearest_caption(picture_item, doc, FIGURE_PATTERN)


def find_table_header(table_item, doc) -> Optional[str]:
    """Nearest 'Table N' caption on the table's page."""
    return _nearest_caption(table_item, doc, TABLE_PATTERN)


def find_table_footnote(table_item, doc) -> Optional[str]:
    """
    Nearest text below the table on the same page, weighting vertical distance over horizontal misalignment.
    """
    page_no, bbox = _first_bbox(table_item)
    if bbox is None:
        return None
    table_center_x = (bbox.l + bbox.r) / 2

    candidates = []
    for text_item in doc.texts:
        text = text_item.text.strip()
        if not text:
            continue
        text_page, text_bbox = _first_bbox(text_item)
        if text_page != page_no or text_bbox is None:
            continue
        # Only consider text below the table
        if text_bbox.t >= bbox.b:
            continue
        vertical_distance = bbox.b - text_bbox.t
        horizontal_distance = abs((text_bbox.l + text_bbox.r) / 2 - table_center_x)
        candidates.append((vertical_distance + horizontal_distance * 0.3, text))

    return min(candidates, key=lambda c: c[0])[1] if candidates else None
