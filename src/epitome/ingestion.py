"""
Docling-based extraction of text, tables and figures (with captions and page locations) from papers.

Each processed document becomes a dict:

    {
        'Full text': str,
        'Text sections': [(text, page_no, bbox), ...],
        'Text section Headers': [section type for each text section, ...],
        'Headers': [raw section header text, ...],
        'Tables': [{'captions', 'footnotes', 'full_text', 'image_path', 'location': [page_no, bbox], 'table_no'}, ...],
        'Images': [{'captions', 'footnotes', 'full_text', 'text_sections', 'image_path',
                    'location': [(page_no, bbox), ...], 'image_no'}, ...],
    }

Figures sharing a caption are stitched into one image; 'text_sections' of an image is OCR of that image.
"""
import json
import logging
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    RapidOcrOptions,
    TesseractCliOcrOptions,
    TesseractOcrOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from openpyxl import load_workbook

from .captions import (
    assign_caption,
    extract_texts_from_refs,
    find_caption_for_figure,
    find_table_footnote,
    find_table_header,
    get_figure_number_from_caption,
    assign_section_types,
)
from .config import IMAGE_RESOLUTION_SCALE
from .images import stitch_images

logger = logging.getLogger(__name__)

OCR_OPTIONS = {
    "tesseract_cli": TesseractCliOcrOptions,
    "tesseract": TesseractOcrOptions,
    "easyocr": EasyOcrOptions,
    "rapidocr": RapidOcrOptions,
}

SUPPORTED_SUFFIXES = {'.pdf', '.docx', '.xlsx', '.pptx', '.html', '.md', '.csv', '.png'}


def build_converter(ocr_method: str, ocr_arguments: dict) -> DocumentConverter:
    """
    Docling converter for papers and their supplementary files, rendering page/table/picture images and running
    OCR on PDFs with the given engine.

    :param ocr_method: one of OCR_OPTIONS
    :param ocr_arguments: keyword arguments for that engine's options class
    """
    if ocr_method not in OCR_OPTIONS:
        raise ValueError(f"Unknown OCR engine {ocr_method!r}. Choose from: {list(OCR_OPTIONS)}")

    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = IMAGE_RESOLUTION_SCALE
    pipeline_options.generate_page_images = True
    pipeline_options.generate_picture_images = True
    pipeline_options.do_ocr = True
    pipeline_options.ocr_options = OCR_OPTIONS[ocr_method](**ocr_arguments)

    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.IMAGE,
            InputFormat.DOCX,
            InputFormat.XLSX,
            InputFormat.PPTX,
            InputFormat.HTML,
            InputFormat.MD,
            InputFormat.CSV,
        ],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        },
    )


def _first_location(item):
    if len(item.prov) == 0:
        return None, None
    return item.prov[0].page_no, item.prov[0].bbox


def _ocr_image(image_path, converter: DocumentConverter):
    """OCR an image with docling: full text and (text, page_no, bbox) sections."""
    texts = converter.convert(image_path).document.texts
    return " ".join(t.text for t in texts), [(t.text, *_first_location(t)) for t in texts]


def _extract_text(doc) -> Dict:
    items = [(text_item.text, text_item.label.name == 'SECTION_HEADER') for text_item in doc.texts]
    full_text = ''.join(text + ' ' for text, _ in items)
    text_sections = [(text_item.text.strip(), *_first_location(text_item)) for text_item in doc.texts]
    text_section_types = assign_section_types(items)
    headers = [text for text, is_header in items if is_header]
    return {'Full text': full_text, 'Text sections': text_sections, 'Text section Headers': text_section_types,
            'Headers': headers}


def _extract_tables(doc, output_path: Path, doc_filename: str, sheet_names: Dict) -> list:
    tables = []
    for i, table_item in enumerate(doc.tables):
        if not (hasattr(table_item, "data") and table_item.data and hasattr(table_item.data, "grid")):
            continue

        # Tables docling can't render (e.g. from spreadsheets) are saved as CSV instead.
        image = table_item.get_image(doc)
        if image:
            table_path = output_path / f"{doc_filename}-table-{i + 1}.png"
            image.save(table_path, "PNG")
        else:
            table_path = output_path / f"{doc_filename}-table-{i + 1}.csv"
            table_item.export_to_dataframe(doc).map(lambda x: str(x).strip()).to_csv(table_path)

        table_text = [cell.text.strip() for row in table_item.data.grid for cell in row if cell.text]

        captions = extract_texts_from_refs(table_item.captions, doc)
        footnotes = extract_texts_from_refs(table_item.footnotes, doc)
        header = find_table_header(table_item, doc)
        if header:
            captions = [header]
        footnote = find_table_footnote(table_item, doc)
        if footnote:
            footnotes = [footnote]

        page_no, bbox = _first_location(table_item)
        # Spreadsheet "pages" are sheets; label their tables by sheet name.
        table_no = sheet_names.get(page_no) or assign_caption(captions, footnotes)

        tables.append({'captions': captions, 'footnotes': footnotes, 'full_text': table_text,
                       'image_path': str(table_path), 'location': [page_no, bbox], 'table_no': table_no})
    return tables


def _extract_images(doc, output_path: Path, doc_filename: str, converter: DocumentConverter) -> list:
    pictures = []
    for i, fig_item in enumerate(doc.pictures):
        image = fig_item.get_image(doc)
        if not image:
            continue
        image_path = output_path / f"{doc_filename}-picture-{i + 1}.png"
        image.save(image_path, "PNG")

        captions = extract_texts_from_refs(fig_item.captions, doc)
        footnotes = extract_texts_from_refs(fig_item.footnotes, doc)
        caption = find_caption_for_figure(fig_item, doc)
        if caption:
            captions = [caption]

        pictures.append({'captions': captions, 'footnotes': footnotes, 'image_path': str(image_path),
                         'location': _first_location(fig_item)})

    # Pictures sharing a caption are taken to be panels of one figure and stitched together.
    grouped = defaultdict(list)
    for picture in pictures:
        grouped[" ".join(picture['captions']).strip() or picture['image_path']].append(picture)

    images = []
    for caption, entries in grouped.items():
        if len(entries) == 1:
            image_path = entries[0]['image_path']
            footnotes = entries[0]['footnotes']
        else:
            fig_no = get_figure_number_from_caption(caption)
            image_path = stitch_images([e['image_path'] for e in entries],
                                       output_path / f"{doc_filename}-stitched-{fig_no}.png", direction="vertical")
            footnotes = []
        full_text, text_sections = _ocr_image(image_path, converter)
        images.append({
            'captions': entries[0]['captions'],
            'footnotes': footnotes,
            'full_text': full_text,
            'text_sections': text_sections,
            'image_path': image_path,
            'location': [e['location'] for e in entries],
            'image_no': assign_caption([caption], []),
        })
    return images


def extract_document(conv_res, converter: DocumentConverter, output_path: Path, doc_filename: str) -> Dict:
    """
    Extract text, tables and figures from one docling conversion result, writing the docling JSON, page images,
    and table/figure images under output_path with doc_filename as prefix.

    :param conv_res: docling ConversionResult
    :param converter: converter, reused to OCR extracted figures
    :param output_path: directory to write into
    :param doc_filename: prefix for written files
    :return: extracted document dict (see module docstring)
    """
    doc = conv_res.document
    input_file = Path(conv_res.input.file)

    sheet_names = {}
    if input_file.suffix.lower() == '.xlsx':
        wb = load_workbook(input_file, read_only=True)
        sheet_names = {i + 1: name for i, name in enumerate(wb.sheetnames)}
        wb.close()

    with open(output_path / f'{doc_filename}_docling.json', 'w') as f:
        json.dump(doc.export_to_dict(), f)

    for page_no, page in doc.pages.items():
        if page.image:
            page.image.pil_image.save(output_path / f"{doc_filename}_page_{page_no}.png")

    extracted = _extract_text(doc)
    extracted['Tables'] = _extract_tables(doc, output_path, doc_filename, sheet_names)
    extracted['Images'] = _extract_images(doc, output_path, doc_filename, converter)
    return extracted


def extract_elements_basic(file_path, output_path, ocr_method: str = 'tesseract_cli',
                           ocr_arguments: Optional[dict] = None) -> Dict:
    """
    Extract a single paper into output_path/<file stem>/, pickled there as content.p.

    :param file_path: paper to extract
    :param output_path: parent directory for the output
    :param ocr_method: OCR engine, one of OCR_OPTIONS
    :param ocr_arguments: keyword arguments for the OCR engine options
    :return: extracted document dict (see module docstring)
    """
    if ocr_arguments is None:
        ocr_arguments = {'force_full_page_ocr': False, 'lang': ['eng']}
    file_path = Path(file_path)
    output_dir = Path(output_path) / file_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    converter = build_converter(ocr_method, ocr_arguments)
    extracted = extract_document(converter.convert(file_path), converter, output_dir, file_path.stem)

    with open(output_dir / 'content.p', 'wb') as f:
        pickle.dump(extracted, f)
    return extracted


def extract_elements_directory(directory_path, output_path, ocr_method: str = 'rapidocr',
                               ocr_arguments: Optional[dict] = None) -> Dict[str, Dict]:
    """
    Extract every supported file in a directory (a paper and its supplementary files) into output_path,
    pickled there as docling_content.p. Files that fail to convert are logged and skipped.

    :param directory_path: directory of input files
    :param output_path: directory for the output
    :param ocr_method: OCR engine, one of OCR_OPTIONS
    :param ocr_arguments: keyword arguments for the OCR engine options
    :return: dict keyed on file name with '.' replaced by '_' (e.g. 'paper_pdf'), values are extracted
        document dicts (see module docstring)
    """
    if ocr_arguments is None:
        ocr_arguments = {'force_full_page_ocr': False, 'lang': ['english'], 'backend': 'onnxruntime'}
    directory_path, output_path = Path(directory_path), Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    converter = build_converter(ocr_method, ocr_arguments)
    # raises_on_error=False: one unparseable file (a corrupt download, an HTML error page saved as .docx, ...)
    # would otherwise abort the whole batch, losing every other file in the directory. Instead docling yields
    # a result with status=FAILURE for that file, which is skipped below.
    conv_results = converter.convert_all(
        sorted(f for f in directory_path.glob('*') if f.suffix.lower() in SUPPORTED_SUFFIXES),
        raises_on_error=False,
    )

    outputs = {}
    for conv_res in conv_results:
        if conv_res.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
            logger.warning(f"Skipping {conv_res.input.file} - docling conversion failed "
                           f"({conv_res.status.value}): {conv_res.errors}")
            continue
        doc_filename = Path(conv_res.input.file).name.replace('.', '_')
        outputs[doc_filename] = extract_document(conv_res, converter, output_path, doc_filename)

    with open(output_path / 'docling_content.p', 'wb') as f:
        pickle.dump(outputs, f)
    return outputs
