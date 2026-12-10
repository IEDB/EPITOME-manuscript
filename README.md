# EPITOME

This repository holds the code accompanying the manuscript. The model is not bundled: EPITOME talks to a local
OpenAI-compatible server (vLLM) so the same code runs against any served checkpoint.

## Installation

Python 3.10 or newer.

```bash
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Serving the model

Runtime settings are read from `runtime-env.sh`: the checkpoint to serve and the host and port to serve it on.

```bash
export MODEL="Qwen/Qwen2.5-VL-32B-Instruct"   # the model used in the manuscript
```

**NVIDIA GPUs, no container.** Creates a virtual environment for vLLM on first use and serves in the background
(in tmux if available), or in the foreground with `--foreground`:

```bash
bash run_vllm_nvidia.sh --tensor-parallel-size 4
```

**Intel Gaudi.** `qwen2_5_vl_setup.sh` builds vLLM and vllm-gaudi from the commits pinned in `build-vars.sh` and
starts the server; `Dockerfile-backend` and `run-container.sh` do the same inside a container.

Both routes pass `chat_template.jinja` to vLLM, so that file must sit beside the scripts.

## Running the pipeline on a paper

```bash
python scripts/epitome-run.py --pdf papers/15583017.pdf --output_path outputs
```

The script converts the PDF, then repeats the extraction ten times so that variability can be measured, writing
one set of files per replicate.

| Option | Default | Meaning |
|---|---|---|
| `--pdf` | required | the paper to process |
| `--output_path` | `outputs` | directory to write into; results go to `<output_path>/<pdf stem>/` |
| `--port` | `8001` | port of the vLLM server on localhost |
| `--model_name` | the served model | name sent with each request |
| `--questions` | all three | which per-peptide questions to ask: `organism`, `mhc`, `object_type` |
| `--text-first` | off | put the paper text before the peptide, so a prefix-caching server prefills each paper once |
| `--no-hla` | off | skip the paper-level MHC identification |
| `--docling` | none | reuse an existing `docling_content.p` instead of converting the PDF again |
| `--standardize-organisms` | off | resolve organism answers to NCBI Taxonomy during the run rather than afterwards |
| `--timeout` | 120 s | per-request timeout; raise it for large papers or a heavily loaded server |
| `--moe_calls`, `--moe_threshold` | 5, 3 | votes cast and votes required by the peptide jury |

### Output

```
<output_path>/<pdf stem>/
    docling_content.p                     the converted document: text, sections, tables, figures
    <stem>-table-N.png, -picture-N.png    the rendered crops the model is shown
    timings.tsv                           per-stage and per-request timings, with token counts
    peptides/peptides_inference_<i>.p     candidate peptides and where each was found
    peptides/peptides_tables_<i>.p        the answers per peptide: organism, MHC allele, object type
    mhc/hla_inference_<i>.p               MHC molecule names found anywhere in the paper
```

`<i>` is the replicate, 0 to 9. The peptide entries record how each was found, by regular expression over the
text or read from a table or figure by the model, together with the model's confidence, which allows the two
sources of evidence to be scored separately.
