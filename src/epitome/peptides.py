import re
from functools import cache

VALID_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

PEPTIDE_PATTERN = re.compile(r"[A-Z]{7,}")

PAPER_STOPWORDS = {'MATERIALS', 'METHODS', 'SUPPLEMENTARY', 'RESEARCH', 'SYFPEITHI', 'RESULTS', 'DISCUSSION',
                   'INTRODUCTION', 'REFERENCES', 'SCALEPACK', 'ARTICLE', 'ACCESS', 'REFMAC', 'REFMACS', 'PEPTIDE',
                   'ANTIGEN', 'TARGETS', 'TREATMENTS', 'STATEMENT', 'MATERIAL', 'SCIENTIFIC'}

SOFTWARE_STOPWORDS = {'NETMHCI', 'NETMHCPAN', 'NETMHCII', 'RANKPEP'}


@cache
def stopwords() -> frozenset:
    """
    Upper-cased English words (NLTK + sklearn stopwords and the top 500k wordfreq words) plus paper/software
    terms that look like peptides. Built on first use since loading wordfreq is slow.
    """
    from nltk.corpus import stopwords as nltk_stopwords
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    import wordfreq

    words = set(nltk_stopwords.words('english')).union(ENGLISH_STOP_WORDS)
    words.update(wordfreq.top_n_list("en", 500000))
    words.update(SOFTWARE_STOPWORDS)
    return frozenset(w.upper() for w in words).union(PAPER_STOPWORDS)


def is_valid_peptide(sequence: str) -> bool:
    """
    Whether a candidate string is plausibly a linear peptide sequence: amino acid letters only, not a DNA
    sequence, 3-50 residues, and not an English word.
    """
    if not all(c in VALID_AMINO_ACIDS for c in sequence):
        return False
    if all(c in "GATC" for c in sequence):
        return False
    if not (sequence.isalpha() and sequence.isascii() and 3 <= len(sequence) <= 50):
        return False
    return sequence not in stopwords()


def peptide_regex(text: str) -> list:
    """
    Find candidate peptide sequences (runs of 7+ capitals that pass is_valid_peptide) in text.
    """
    return [match for match in PEPTIDE_PATTERN.findall(text) if is_valid_peptide(match)]
