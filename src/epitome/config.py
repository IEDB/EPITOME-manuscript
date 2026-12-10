import os
from importlib.resources import files

import yaml

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-32B-Instruct"

# Number of least confident tokens averaged for a VLM response's confidence (see llm.get_logprobs_lowest_k).
DEFAULT_K_TOKENS = 10

# How MHC and organism names are standardized: the packaged synonym dictionary and the NCBI E-utilities
# ('default'), or the MRO and NCBITaxon ontologies via the Ontology Lookup Service ('ols'). See epitome.ols.
DEFAULT_LOOKUP = 'default'
OLS_LOOKUP = 'ols'
LOOKUPS = (DEFAULT_LOOKUP, OLS_LOOKUP)

# Scale at which docling renders page/table/picture images: 1.0 is 72 DPI, so the default 4.0 is 288 DPI. Table
# and figure crops are cut from that raster, so this fixes how many pixels a printed character gets and nothing
# downstream can recover detail lost here. Journal artwork is typically embedded at 300 ppi, which 288 DPI
# captures: at 144 DPI a capital letter in a dense sequence figure is about 5 px wide and 6 px tall, and the
# vision encoder's 14 px patch then spans nearly three characters, which is why such figures are misread rather
# than read. Visual tokens per image grow with the square of this, so MAX_VISUAL_TOKENS (see images.py) has to
# allow for it or the larger crop is just downsampled again before it is sent.
IMAGE_RESOLUTION_SCALE = float(os.environ.get('EPITOME_IMAGE_SCALE', 4.0))

SYSTEM_PROMPT = """You are an intelligent AI assistant that is an expert in understanding and answering questions
            about immunology. As an immunology expert, you are given snippets from real immunology papers,
            and you are tasked to extract specific information from the text and images provided as context."""

with open(files("epitome").joinpath("formatted_queries.yaml"), 'r') as f:
    QUERIES = yaml.safe_load(f)
