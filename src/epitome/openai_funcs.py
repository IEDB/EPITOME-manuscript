"""
Entity extraction from whole files with hosted models, as a baseline to the main (per-table/per-figure or
per-page) pipeline: extract_peptides_from_file uses OpenAI directly (Responses API), while
identify_entities_from_pdf_openrouter sends the whole PDF to any OpenRouter-hosted model (Chat Completions API).
"""
import os
from pathlib import Path
from typing import Dict, Optional

from openai import OpenAI

from .config import QUERIES, SYSTEM_PROMPT
from .images import encode_image
from .llm import as_list, evaluate_expression, query_lm
from .mhc import clean_hla_match
from .peptides import is_valid_peptide

PEPTIDE_PROMPT = "Return a list of all the epitope linear sequences studied in this paper or document associated with the paper. \
                    Return the amino acid sequences as a list, e.g, ['SIINFEKL', 'GILGPFVTL']. If none are studied, return None"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def create_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def create_openrouter_client(api_key: Optional[str] = None) -> OpenAI:
    """
    OpenAI client pointed at OpenRouter. Falls back to the OPENROUTER_API_KEY env var if api_key isn't given.

    :raises ValueError: if no api_key is given and OPENROUTER_API_KEY isn't set
    """
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("No OpenRouter API key: pass api_key or set the OPENROUTER_API_KEY env var.")
    return OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)


def extract_peptides_from_file(file_path: str, client: OpenAI, model: str = 'gpt-5-mini', prompt: str = PEPTIDE_PROMPT):
    """
    Ask an OpenAI model for the peptides in a file: images are sent inline, other files uploaded.
    Returns the parsed response (a list of peptides, or None).
    """
    suffix = Path(file_path).suffix.lower()
    if suffix in ['.png', '.jpg']:
        mime_type = 'image/jpeg' if suffix == '.jpg' else 'image/png'
        file_content = {"type": "input_image", "image_url": f"data:{mime_type};base64,{encode_image(file_path)}"}
        content = [{"type": "input_text", "text": prompt}, file_content]
    else:
        with open(file_path, "rb") as f:
            file = client.files.create(file=f, purpose="user_data")
        content = [{"type": "input_file", "file_id": file.id}, {"type": "input_text", "text": prompt}]

    response = client.responses.create(model=model, input=[{"role": "user", "content": content}])
    return evaluate_expression(response.output_text)


def identify_entities_from_pdf_openrouter(file_path: str, client: OpenAI, model: str = 'openai/gpt-5-mini',
                                          prompt: str = SYSTEM_PROMPT, pdf_engine: str = 'pdf-text',
                                          filter_mhc: bool = False) -> Dict:
    """
    Ask an OpenRouter-hosted model (default gpt-5-mini) for peptides, MHC molecule names, and the
    peptide-specific MHC allele(s), sending the entire PDF as a single file rather than per-table/per-figure
    or per-page (see entities.identify_peptides / identify_entities_from_pages).

    :param file_path: path to the PDF
    :param client: openai client pointed at OpenRouter, see create_openrouter_client
    :param model: OpenRouter model id, e.g. 'openai/gpt-5-mini'
    :param prompt: system prompt
    :param pdf_engine: OpenRouter PDF-parsing engine used for models without native file input - 'pdf-text'
        (free, well-structured PDFs), 'mistral-ocr' (scanned/image PDFs), or 'native'
    :param filter_mhc: whether to standardize MHC names against the synonym dictionary, dropping unknown ones
    :return: {'peptides', 'mhc_molecules', 'peptide_mhc'}, where peptide_mhc maps each peptide found to the
        model's parsed answer for which MHC allele(s) present it
    """
    file_part = {
        "type": "file",
        "file": {"filename": Path(file_path).name,
                "file_data": f"data:application/pdf;base64,{encode_image(file_path)}"},
    }
    extra_args = {"extra_body": {"plugins": [{"id": "file-parser", "pdf": {"engine": pdf_engine}}]}}

    def ask(query: str):
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": [file_part, {"type": "text", "text": query}]}]
        response, _, _ = query_lm(client, messages, model=model, parsing_func=evaluate_expression,
                                  extra_args=extra_args)
        return response

    peptides = [p for p in as_list(ask(QUERIES['peptide_query']['instruction']))
               if isinstance(p, str) and is_valid_peptide(p)]

    mhc_molecules = [m for m in (clean_hla_match(m, filter=filter_mhc)
                                 for m in as_list(ask(QUERIES['hla_query']['instruction'])) if isinstance(m, str))
                     if m]

    peptide_mhc = {
        peptide: ask(f"For the peptide sequence {peptide}: " + QUERIES['mhc_allele_name']['instruction'])
        for peptide in peptides
    }

    return {'peptides': peptides, 'mhc_molecules': mhc_molecules, 'peptide_mhc': peptide_mhc}
