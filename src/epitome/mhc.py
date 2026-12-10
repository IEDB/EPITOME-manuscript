import re
from functools import cache
from importlib.resources import files
from typing import Optional

import pandas as pd

MHC_PATTERN = re.compile(
    r"""
    (?<![A-Za-z0-9])(
        # ---- paired HLA class II (α/β) ----
        HLA-(
            DPA1|DQA1|DRA
        )\*\d+(?::\d+)*\s*/\s*
        (?:HLA-)?(
            DPB1|DQB1|DRB1|DRB3|DRB4|DRB5
        )\*\d+(?::\d+)*

        | # ---- canonical single HLA alleles ----
        # A single-letter locus needs the HLA prefix or an allele suffix (HLA-B, HLA-A*02:01, B*27:05): on its own
        # it would match every 'a', 'b', 'c', 'e' or 'g' in running text (the pattern ignores case). The
        # multi-letter loci are unambiguous with or without the prefix. A locus without an allele suffix must not
        # run on into letters, or 'HLA class I' would give HLA-C and 'HLA-Cw4' HLA-C (digits may follow: HLA-A2
        # still matches as HLA-A). After an allele suffix letters are allowed: DRB1*15:02P, 'DRB1*08:01restricted'.
        (?:
            HLA[-\s]*(?:A|B|C|E|F|G)(?:\*\d+(?::\d+)*|(?![A-Za-z]))
          | (?:A|B|C|E|F|G)\*\d+(?::\d+)*
          | (?:HLA[-\s]*)?(?:DPA1|DPB1|DQA1|DQB1|DRA|DRB1|DRB3|DRB4|DRB5)(?:\*\d+(?::\d+)*|(?![A-Za-z]))
        )
        (?:\s+class\s+[IVX]+)?

        | # ---- compact & dotted HLA forms ----
        HLA[-\s]?(?:A|B|C)\d{4,6}
        | HLA[-\s]?(?:A|B|C)\d+\.\d+

        | # ---- HLA-Cw style ----
        (?:HLA[-\s]*)?Cw\d+(?:\.\d+)?

        | # ---- HLA serotype-style (DQ2, DR3, etc.) ----
        # Without a number the locus must not run on into letters ('HLA-driven' is not HLA-DR); with one, letters
        # may follow (HLA-DR2a, 'HLA-DQ5restricted').
        \(?HLA[-\s]?(?:DQ|DR|DP)(?:\d{1,2}|(?![A-Za-z]))\)?

        | # ---- murine alleles and haplotypes ----
        (?:^|[\s\(\[,;])                # space or punctuation before
        (?:
            H-?2[-/]?(?:K|D|L)[bdkqst]  # H-2Kb, H2-Kb, H-2Kd, etc.
          | H-?2[a-z]                   # H-2b, H-2d haplotypes
          | (?:K|D|L)[bdkqst]           # Kb, Kd, Ld, Dd
          | I[-/]?(?:A|E)[bdkstpq]?    # I-Ak, IA^b, IEk, etc.
          | I-A[bdkstpq]?              # explicit I-A / I-Ab / I-Ak
          | Qa-1[b]?                    # Qa-1 or Qa-1b
        )
        (?=[\s\)\],;:.!?])              # space or punctuation after
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

SUPERSCRIPT_MAP = {
    '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
    '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
    '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')',
    'ᵃ': 'a', 'ᵇ': 'b', 'ᶜ': 'c', 'ᵈ': 'd', 'ᵉ': 'e',
    'ᶠ': 'f', 'ᵍ': 'g', 'ʰ': 'h', 'ⁱ': 'i', 'ʲ': 'j',
    'ᵏ': 'k', 'ˡ': 'l', 'ᵐ': 'm', 'ⁿ': 'n', 'ᵒ': 'o',
    'ᵖ': 'p', 'ʳ': 'r', 'ˢ': 's', 'ᵗ': 't', 'ᵘ': 'u',
    'ᵛ': 'v', 'ʷ': 'w', 'ˣ': 'x', 'ʸ': 'y', 'ᶻ': 'z'}


@cache
def mhc_synonyms() -> dict:
    """
    Packaged MHC synonym dictionary (key=synonym, value=valid MHC name).
    """
    return pd.read_pickle(files("epitome").joinpath("ontologies", "mhc_synonyms.p"))


@cache
def mhc_allele_to_class() -> dict:
    """
    Packaged MHC class dictionary (key=valid MHC name, value='Class I', 'Class II' or 'non classical').
    """
    return pd.read_pickle(files("epitome").joinpath("ontologies", "mhc_allele_to_class.p"))


@cache
def _normalized_mhc_synonyms() -> dict:
    return {standardize(p): v for p, v in mhc_synonyms().items()}


# The asterisk of an allele name is often set in a symbol font, and the PDF text layer then carries another glyph
# in its place: the asterisk operator '∗', the low asterisk '⁎', a fullwidth '＊', a control character such as
# '\x03' or the replacement character '\ufffd', frequently with a space on either side ('HLA-A \x03 02:01'). Any
# such glyph (or a spaced-out real asterisk) between an alphanumeric and a digit is restored to a bare '*' before
# the regex runs, so 'HLA-A \x03 02:01' matches as HLA-A*02:01 rather than stopping at the locus HLA-A.
ASTERISK_STANDINS = re.compile(r'(?<=[A-Za-z0-9])\s?[*\u2217\u204e\uff0a\u2731\u066d\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]\s?(?=\d)')


def restore_asterisks(text: str) -> str:
    """Replace the glyphs a PDF text layer uses in place of the asterisk of an allele name with '*'."""
    return ASTERISK_STANDINS.sub('*', text)


def spot_mhc(text: str) -> list:
    """
    Regex search for MHC molecule names in text.

    :param text: text to search for MHC molecule names
    """
    return [m.group(1).strip() for m in MHC_PATTERN.finditer(restore_asterisks(text))]


def standardize(name: str) -> str:
    """
    Normalize a putative MHC molecule name for synonym lookup: drop dashes, spaces and carets, lowercase, and map
    superscript characters to plain ones.

    :param name: putative mhc molecule name
    :type name: str
    """
    name = name.replace('-', '').replace(' ', '').replace('^', '').lower()
    return ''.join(SUPERSCRIPT_MAP.get(char, char) for char in name)


def standardize_mhc_name(mhc_name: str, synonyms: Optional[dict] = None) -> Optional[str]:
    """
    Map a putative MHC name to its valid name via the synonym dictionary, trying the name as-is, normalized, and
    with an 'hla'/'h2' prefix. Returns None if no synonym matches.

    :param mhc_name: putative MHC name
    :type mhc_name: str
    :param synonyms: synonym dictionary where keys are synonyms, values are valid vocabulary. Defaults to the
        packaged synonym dictionary.
    :type synonyms: dict
    """
    if synonyms is None:
        synonyms, normalized = mhc_synonyms(), _normalized_mhc_synonyms()
    else:
        normalized = {standardize(p): v for p, v in synonyms.items()}
    if mhc_name in synonyms:
        return synonyms[mhc_name]
    mhc_name = standardize(mhc_name)
    for prefix in ['', 'hla', 'h2']:
        if prefix + mhc_name in normalized:
            return normalized[prefix + mhc_name]
    return None


def clean_hla_match(name: str, filter: bool = False, synonyms: Optional[dict] = None) -> Optional[str]:
    """
    Return the MHC name unchanged, or with filter=True its standardized name (None if it isn't a known MHC).

    :param name: putative MHC molecule name
    :type name: str
    :param filter: whether to standardize/filter for validity
    :type filter: bool
    :param synonyms: synonym dictionary, defaults to the packaged one
    :type synonyms: dict
    """
    if filter:
        return standardize_mhc_name(name, synonyms=synonyms)
    return name


def hla_regex(text: str, filter: bool = False) -> list:
    """
    Find MHC molecule names in text, standardized and filtered if filter=True.
    """
    matches = [clean_hla_match(match, filter=filter) for match in spot_mhc(text)]
    return [match for match in matches if match]
