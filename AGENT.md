# AGENT.md — Complete Offline PDF-to-Q&A Dataset Generation Pipeline

## 1. Mission and success criteria

Build a local-first, offline, resumable pipeline that converts a PDF into a high-quality, evidence-grounded Q&A dataset for later supervised fine-tuning (SFT).

The pipeline must process:
- Native PDF text and structured paragraphs.
- Scanned pages and OCR text.
- Printed and handwritten content, subject to recognition quality and review.
- Tables, including multi-page tables and merged cells.
- Images, diagrams, charts, maps, schedules and Gantt charts.
- Captions, legends, axes, symbols, notes, footnotes and nearby explanations.
- Facts and relationships that connect distant pages or sections.
- Different user phrasings, perspectives, question intents and levels of understanding.

The objective is to generate the largest useful set of distinct, accurate, non-duplicate Q&A pairs supported by the PDF. Do not impose a fixed number of Q&A pairs per page, chunk, table, image or fact.

### Accuracy limitation

Do not promise 100% answerability or 100% accuracy. No finite dataset, OCR engine, small language model or automated pipeline can guarantee a correct answer to every possible question. Some PDFs contain missing information, illegible handwriting, ambiguous diagrams or facts that are not stated.

The system must:
1. Maximize supported evidence and question-intent coverage.
2. Preserve source provenance so every answer can be traced to the PDF.
3. Test unseen paraphrases and question styles.
4. Mark uncertain extraction or reasoning for review.
5. Return `INSUFFICIENT_EVIDENCE` when the PDF does not support an answer.
6. Never invent facts to force a complete answer.

A later fine-tuned model may still fail on unseen questions. Reliable document-grounded answering at inference time may require supplying relevant PDF evidence to the model. This project is the dataset-generation pipeline, not a live RAG service or chatbot.

## 2. Offline and hardware constraints

Target machine:
- Windows 11, 64-bit.
- Intel Core 3 100U.
- 12 GB RAM.
- Intel integrated graphics.
- CPU-only execution; no CUDA assumed.

Mandatory rules:
1. Run inference on CPU.
2. Do not install CUDA, vLLM or GPU-only packages.
3. Do not load all models into memory simultaneously.
4. Process pages, images, OCR and embeddings in small batches.
5. Load one major model at a time and release it before loading another.
6. Model downloads are a separate, explicit preparation step. Never download weights automatically during pipeline execution.
7. Do not silently upgrade, downgrade, uninstall or replace packages.
8. Never modify the original PDF.
9. Never automatically delete source evidence, intermediate files, rejected candidates, review records, logs or checkpoints.
10. Use atomic file writes and SQLite transactions.
11. If a dependency or model is missing or incompatible, stop and report the exact issue.
12. No live API calls, cloud inference, remote OCR, hosted embeddings or runtime network access.
13. After packages and model files have been prepared, execution must work with network access disabled.
14. Do not use online services as a fallback.
15. Test with a small representative PDF sample before processing the full document.

Use 64-bit Python 3.11 as the initial baseline. Verify exact Windows compatibility for PaddlePaddle, PaddleOCR and all model dependencies. Do not assume Python 3.13 compatibility.

## 3. Selected local models

Use these local model repositories unless the project owner explicitly changes them:

| Purpose | Model | Use |
|---|---|---|
| Main text LLM | `Qwen/Qwen2.5-0.5B-Instruct` | Atomic fact extraction, five-stage Q&A generation, preliminary judging and JSON repair |
| Vision-language model | `HuggingFaceTB/SmolVLM2-256M-Video-Instruct` | Visual descriptions of images, diagrams, charts, maps and schedules |
| Embedding model | `BAAI/bge-small-en-v1.5` | Semantic similarity, candidate relationship discovery and duplicate candidate detection |
| Handwriting OCR (optional specialist) | `microsoft/trocr-small-handwritten` | Recognition of supported handwritten text crops where the model is suitable |

The handwriting model is optional and must be tested against the document's writing style and language. It is not a universal handwriting recognizer. Keep PaddleOCR as the general OCR route and send handwriting that is not recognized reliably to review.

### Tokenizer

Use the tokenizer belonging to `Qwen/Qwen2.5-0.5B-Instruct` for token counting and Qwen input/output accounting. Do not install a separate Qwen2.5-3B tokenizer.

### Model limitations

- Qwen2.5-0.5B is a small model. It can miss relationships, produce weak reasoning, malformed JSON, incomplete answers or incorrect judgments.
- SmolVLM2-256M may miss small labels, dense chart values, map symbols and fine visual details.
- TrOCR-small-handwritten may fail on cursive, low-resolution, multilingual or unusual handwriting.
- BGE similarity is a candidate-discovery signal, not proof that two items are related.
- A model-generated `PASS` is not independent proof of correctness.
- Preserve uncertain results as `REVIEW`; never force them to `PASS`.

## 4. Environment setup with uv

Use `uv` and a project-local virtual environment. Do not install project dependencies globally.

```powershell
mkdir pdf-to-qa
cd pdf-to-qa
uv python install 3.11
uv venv --python 3.11
.venv\Scripts\activate
python --version
uv --version
```

Create `requirements.txt` from Section 5, then install into the local environment:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

PyTorch must be the CPU build. Select the compatible CPU wheel using the official PyTorch installation instructions and install it explicitly into `.venv`; do not install a CUDA build by accident.

### PaddleOCR compatibility gate

PaddlePaddle/PaddleOCR compatibility depends on Windows support, Python version and release:
1. Confirm the selected CPU PaddlePaddle release supports Windows and Python 3.11.
2. Install that exact CPU build using its official release instructions.
3. Install a compatible PaddleOCR release.
4. Run import and local OCR smoke tests.
5. Record exact versions.
6. Stop if the chosen versions are incompatible; do not silently replace the OCR engine.

PP-StructureV3 is a PaddleOCR document-structure workflow/API, not necessarily a separate pip distribution. Use only the API exposed by the installed compatible PaddleOCR version.

After the environment passes tests:

```powershell
uv pip freeze --python .venv\Scripts\python.exe > installed-packages.txt
```

Keep this version snapshot. Do not regenerate it during normal pipeline execution.

### Local model preparation

Download model files only during a separate, explicitly approved setup step. Store them locally:

```text
models/
  qwen2.5-0.5b-instruct/
  smolvlm2-256m/
  bge-small-en-v1.5/
  trocr-small-handwritten/       # optional
  model_manifest.json
```

Record repository ID, revision/commit, preparation date and file checksums in `model_manifest.json`. At runtime, load local paths only and set offline mode where supported:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
```

If model files are missing or incomplete, stop. Never attempt an automatic download.

## 5. Package list and responsibilities

Use the following direct dependencies. Resolve and test compatible versions in the Python 3.11 environment; do not invent version pins.

| Package / component | Responsibility |
|---|---|
| `pymupdf` | PDF text, blocks, spans, coordinates, image extraction and page rendering |
| `opencv-python-headless` | Deskew, denoise, thresholding, line detection, contour detection, image preprocessing and chart geometry |
| `Pillow` | Image loading, cropping, conversion and saving |
| `numpy` | Image arrays, pixel-coordinate calculations and numerical operations |
| `paddlepaddle` | CPU runtime for PaddleOCR; exact compatible build must be verified |
| `paddleocr` | OCR and supported layout/table extraction |
| PP-StructureV3 API | Table/layout recognition through the installed PaddleOCR release |
| `symspellpy` | Spelling suggestions; never blindly correct names or technical terms |
| `python-dateutil` | Date parsing and normalization |
| `spacy` | Sentence segmentation and entity extraction; no language-model downloads at runtime |
| `transformers` | Local Qwen, SmolVLM and optional TrOCR loading and tokenizers |
| `torch` | CPU tensor/model execution; install CPU build explicitly |
| `accelerate` | Transformers execution support; it does not create GPU capability |
| `sentence-transformers` | Local BGE embedding loading and encoding |
| `rapidfuzz` | Fuzzy entity-name candidate matching |
| `networkx` | Relationship graph operations |
| `pydantic` | Typed records and validation |
| `jsonschema` | JSON structure validation |
| `pydantic-settings` | Validated application configuration |
| `python-dotenv` | Optional local environment configuration |
| `pytest` | Unit and integration tests |
| `tqdm` | Progress display |
| Python `sqlite3` | Durable state, metadata, relationships, checkpoints and audit records; built in |
| Python standard library | `re`, `decimal`, `json`, `pathlib`, `logging`, `hashlib`, `datetime`, `uuid`, `tempfile`, `os`, `gc`, `shutil`, `collections` |

Example `requirements.txt`:

```text
pymupdf
opencv-python-headless
Pillow
numpy
paddlepaddle
paddleocr
symspellpy
python-dateutil
spacy
transformers
torch
accelerate
sentence-transformers
rapidfuzz
networkx
pydantic
jsonschema
pydantic-settings
python-dotenv
pytest
tqdm
```

The TrOCR model uses the existing `transformers` and CPU `torch` dependencies; it does not require a separate package. PP-StructureV3 is accessed through the compatible PaddleOCR package. Do not add `pypdf`, LanguageTool, vLLM or a separate Qwen2.5-3B tokenizer for this design.

## 6. Project structure

```text
pdf-to-qa/
├── AGENT.md
├── requirements.txt
├── installed-packages.txt
├── pyproject.toml
├── .python-version
├── .gitignore
├── config/
│   ├── pipeline.yaml
│   └── prompts/
│       ├── fact_extraction.txt
│       ├── direct_qa.txt
│       ├── indirect_qa.txt
│       ├── attribute_qa.txt
│       ├── combined_qa.txt
│       ├── cross_page_qa.txt
│       ├── perspective_qa.txt
│       ├── question_coverage.txt
│       └── qa_judge.txt
├── input/
│   └── original.pdf
├── models/
│   ├── qwen2.5-0.5b-instruct/
│   ├── smolvlm2-256m/
│   ├── bge-small-en-v1.5/
│   ├── trocr-small-handwritten/
│   └── model_manifest.json
├── data/
│   ├── raw/
│   ├── page_images/
│   ├── extracted_images/
│   ├── table_crops/
│   ├── map_crops/
│   ├── chart_crops/
│   ├── handwriting_crops/
│   ├── extracted/
│   ├── verified/
│   ├── relationships/
│   ├── chunks/
│   ├── facts/
│   ├── question_intents/
│   ├── qa_candidates/
│   ├── evaluation/
│   └── final/
├── database/
│   └── pipeline.sqlite3
├── checkpoints/
│   ├── pipeline_state.json
│   └── stage_manifests/
├── logs/
├── reports/
├── src/pdf_to_qa/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── database.py
│   ├── checkpoint.py
│   ├── logging_setup.py
│   ├── models/
│   ├── extraction/
│   │   ├── pdf_text.py
│   │   ├── scanned_pages.py
│   │   ├── tables.py
│   │   ├── images.py
│   │   ├── handwriting.py
│   │   ├── maps.py
│   │   ├── charts.py
│   │   └── gantt.py
│   ├── verification/
│   ├── relationships/
│   ├── chunking/
│   ├── facts/
│   ├── question_planning/
│   ├── generation/
│   ├── evaluation/
│   ├── export/
│   └── utils/
└── tests/
```

Keep original PDFs separate from generated output. Never clean data, database, logs or checkpoints as part of an ordinary run.

## 7. End-to-end extraction and storage workflow

### Phase 0 — Preflight and document identity

1. Check that the PDF exists and is readable.
2. Calculate SHA-256 of the PDF.
3. Record file size, page count and metadata.
4. Derive stable `document_id` from the PDF hash.
5. Check disk space, RAM, dependencies and local model files.
6. Confirm CPU-only execution and offline mode.
7. Create/open SQLite.
8. Refuse to reuse state from a different PDF or incompatible configuration without an explicit new-run decision.

### Phase 1 — PDF inventory

Use PyMuPDF to inspect every page and region:
- Page number, dimensions and rotation.
- Native text presence and text volume.
- Text blocks, spans and bounding boxes.
- Embedded images and their positions.
- Likely tables, charts, maps, diagrams and handwriting regions.
- Reading order and section clues.

A page may contain multiple content types. Do not classify an entire mixed page as only text or only scanned content. Persist an inventory and per-region extraction status.

### Phase 2 — Extraction

#### 2A. Native PDF text

Use PyMuPDF to extract text blocks, spans, font information, reading order and coordinates. Preserve headings, paragraphs, lists, headers, footers and footnotes as separate identified elements where possible.

#### 2B. Tables

Use the compatible PaddleOCR layout/table workflow, with PP-StructureV3 where supported. Use native PDF text and rendered table crops as corroborating evidence.

Preserve:
- Table ID and page number(s).
- Caption/title.
- Header rows and column names.
- Row/column indices.
- Cell text and coordinates.
- Merged cells.
- Units, footnotes and notes.
- Continuation links to other pages.
- Original table crop.

Store canonical structured table JSON plus readable Markdown/HTML. Markdown must not be the only representation for complex merged cells. Split large tables by row groups, repeat headers and preserve the parent table ID.

#### 2C. Images, diagrams and figures

Extract embedded images or render relevant regions with PyMuPDF. Preprocess with Pillow/OpenCV. Run SmolVLM2-256M on one image or a small batch.

Ask for factual observations:
- Visible objects/components.
- Labels and captions.
- Diagram nodes and explicitly drawn connections.
- Figure title and annotations.
- Unreadable or uncertain regions.

Keep the original image, crop coordinates, page, nearby text IDs, caption IDs, visual description, model revision and verification status. A model-generated description is an annotation, not original PDF text.

#### 2D. Scanned pages and printed OCR

Render pages with PyMuPDF. Apply orientation correction, deskew, contrast and noise preprocessing with OpenCV/Pillow. Run PaddleOCR in small batches. Store recognized text, confidence, bounding boxes, page number and source crop.

Low-confidence or conflicting OCR must be marked for review. Confidence alone does not prove correctness.

#### 2E. Handwritten content

1. Detect likely handwritten regions using page layout, image regions and OCR characteristics.
2. Preserve the original crop at sufficient resolution; do not discard the uncropped page.
3. Run PaddleOCR as an initial OCR attempt where appropriate.
4. For handwriting that is not recognized reliably, run the optional local `microsoft/trocr-small-handwritten` model on line-level crops.
5. Store each line's recognized text, crop coordinates, page, model ID/revision and confidence/verification status.
6. Compare recognition candidates with the original image. Do not silently choose a guessed word.
7. Keep uncertain names, numbers, dates, abbreviations and technical terms as `REVIEW`.
8. Do not claim handwriting support for languages/scripts not validated in the local model.
9. Link recognized handwritten lines to their parent note, diagram, table or nearby printed text.

Example record:

```json
{
  "element_id": "HAND_LINE_001",
  "element_type": "handwritten_text",
  "page_number": 8,
  "content_original": "text as recognized",
  "asset_path": "data/handwriting_crops/HAND_LINE_001.png",
  "source_method": "trocr_small_handwritten",
  "bbox": [100, 120, 420, 170],
  "verification_status": "needs_review"
}
```

Handwriting recognition is best-effort. Human review is required for unclear or consequential content.

#### 2F. Maps

A map is a structured visual object, not merely a picture caption. Create a dedicated map extraction record.

Extract and preserve:
- Map title and caption.
- Geographic labels and place names.
- Legend entries and symbol-to-label mapping.
- Roads, boundaries, rivers, routes, facilities and other visible features.
- North arrow/orientation where present.
- Scale bar and stated scale where legible.
- Coordinates or grid references where present.
- Labels and their approximate image coordinates.
- Explicitly drawn connections, route direction and adjacency where visually unambiguous.
- Source page, map crop and nearby explanatory paragraphs.

Recommended method:
1. Detect the map region using PDF layout, image regions and visual review.
2. Crop the complete map and retain the original page.
3. Use OCR for printed map labels and the optional handwriting OCR path for handwritten annotations.
4. Use OpenCV for line, contour, symbol and region candidate detection.
5. Use SmolVLM2 for a high-level description and candidate interpretation of the map.
6. Associate labels with nearby symbols/regions only when visual evidence supports the association.
7. Store uncertain symbol meanings or spatial relations as `needs_review`.

Do not infer exact geographic coordinates, distances, route topology, direction or real-world locations from visual proximity alone. If a scale or coordinate system is absent, say so. A map's visual description is not a substitute for verified geographic data.

Example map data:

```json
{
  "map_id": "MAP_001",
  "page_number": 12,
  "title": "Site Layout",
  "labels": [
    {"label_id": "LBL_01", "text": "Main Gate", "bbox": [20, 30, 80, 55]}
  ],
  "legend": [],
  "features": [],
  "relationships": [],
  "scale_text": null,
  "north_arrow_detected": false,
  "verification_status": "needs_review"
}
```

#### 2G. Charts and graphs

Treat charts as structured data plus visual evidence. Do not rely only on a generated image caption.

Extract:
- Chart title and caption.
- Chart type if identifiable.
- X-axis and Y-axis titles.
- Axis tick labels, units and scale (linear/logarithmic if visibly specified).
- Legend entries and series-to-symbol/color/style mapping.
- Data labels and plotted values where readable.
- Category/time labels.
- Trend direction only when supported by the plotted data.
- Footnotes, source notes and nearby explanation.
- Coordinates of plot area, axes, ticks, legend and data marks.

Method:
1. Detect chart crop and plot area.
2. OCR title, labels, ticks, legend and data labels.
3. Use OpenCV to detect axes, gridlines, bars, points, lines and plot boundaries.
4. Use SmolVLM2 for candidate chart structure/interpretation.
5. Associate each series with its legend entry using visible markers, colors or line styles.
6. Calibrate pixel positions against axis ticks before estimating values.
7. Store exact printed data labels separately from visually estimated values.
8. Mark estimates and uncertain readings distinctly; never present pixel-derived estimates as exact source values.

#### 2H. Gantt charts and project schedules

A Gantt chart must be represented as linked schedule data, not flattened into a paragraph or treated as an ordinary table alone.

Extract:
- Schedule/project title and organization.
- Activity ID and exact activity label.
- Duration and duration unit.
- Timeline heading (year/month/week/day) and every readable tick label.
- Timeline grid coordinates.
- Bar start and end pixel coordinates.
- Bar start and end time units, only after calibration to the timeline grid.
- Milestone symbols and their time positions.
- Summary bars, task bars and zero-date markers.
- Dependencies/arrows if explicitly drawn.
- Page, crop and source coordinates for each extracted item.

##### Timeline bar start/end detection

1. Detect the complete Gantt chart region.
2. Detect the timeline grid and its vertical boundaries with OpenCV.
3. OCR the timeline tick labels and identify their order.
4. Map each tick label to its horizontal pixel coordinate.
5. Detect each activity row and its vertical bounds.
6. Detect task bars, summary bars and milestone symbols within each row.
7. Calculate bar start/end positions relative to the calibrated grid.
8. Convert pixel positions to week/month/day values only when the grid calibration is reliable.
9. Store the raw pixel coordinates and calculated time positions together.
10. Verify a sample of bars against the original chart; mark ambiguous boundaries for review.

Do not infer exact start/end values from a blurry bar or from the duration column alone. A duration does not uniquely determine the start date. Do not infer task dependencies unless arrows or explicit text establish them.

Example:

```json
{
  "schedule_id": "GANTT_001",
  "page_number": 1,
  "activity_id": "TASK_03",
  "activity_name": "Basic Engineering",
  "duration_value": 26,
  "duration_unit": "weeks",
  "bar_bbox": [120, 180, 250, 190],
  "start_tick": null,
  "end_tick": null,
  "start_value": null,
  "end_value": null,
  "timeline_calibration_status": "needs_review"
}
```

For a chart like a project implementation schedule with a left-side activity/duration table and a right-side year/week grid, preserve the row alignment between activity text, duration cell and bar. They must share one activity ID.

#### 2I. Visual content verification

For maps, charts, diagrams, handwriting and Gantt charts:
- Keep original page and crop.
- Keep OCR output and visual-model output separately.
- Keep raw pixel coordinates and any derived measurements.
- Store extraction method and model revision.
- Record verification status and reason.
- Never convert uncertain visual interpretations into confirmed facts automatically.

### Phase 3 — Unified element store and relationship model

Use one common element schema across modalities. Keep large images and complex table structures as assets referenced by IDs.

Example:

```json
{
  "document_id": "DOC_HASH",
  "element_id": "EL_UNIQUE_ID",
  "page_number": 1,
  "element_type": "paragraph",
  "content": "Extracted content",
  "source_method": "pymupdf",
  "bbox": [0, 0, 100, 50],
  "section_id": "SEC_ID",
  "parent_element_id": null,
  "confidence": null,
  "asset_path": null,
  "extraction_status": "complete"
}
```

Element types include `heading`, `paragraph`, `list`, `table`, `table_row`, `table_cell`, `image`, `figure`, `caption`, `ocr_block`, `handwritten_text`, `map`, `map_label`, `map_feature`, `chart`, `chart_axis`, `chart_series`, `gantt_schedule`, `gantt_activity`, `milestone`, `footnote`, `header` and `footer`.

Use SQLite for metadata and relationships. Store large assets as files and link them by stable IDs. Preserve original text, normalized text and model-derived descriptions in separate fields.

### Phase 4 — Text and data verification

Use SymSpellPy for spelling suggestions, python-dateutil for date parsing, Decimal for exact numeric/financial values, regex for identifiers and deterministic Python checks for table dimensions, units and dates.

Rules:
- Preserve original and normalized values separately.
- Never overwrite source text with guessed corrections.
- Do not auto-correct proper nouns, technical terms, IDs, map labels or numerical values without evidence.
- Check table row/column counts and repeated headers.
- Check chart axis units and legend-to-series mapping.
- Check Gantt activity-to-bar row alignment and timeline calibration.
- Keep OCR/vision uncertainty visible.
- Status values: `verified`, `needs_review`, `rejected`.

### Phase 5 — Relationship mapping and cross-page linking

Connect:
- Heading to section contents.
- Image to caption and explanatory paragraphs.
- Table to title, notes and nearby explanation.
- Chart to axes, legend, series and explanatory text.
- Map to title, legend, labels, symbols and nearby explanation.
- Gantt activity row to duration, bar and milestone.
- Handwritten note to its parent image, section or nearby printed content.
- Paragraph to footnote.
- Entity mentions across pages.
- Continued tables/figures across pages.
- First-page statements to later-page explanations.
- Related facts across distant sections.

Use section hierarchy, page geometry, reading order, caption references, explicit mentions, entity matching and BGE similarity to discover candidate links. Use NetworkX for graph operations.

Every relationship must store source ID, target ID, relationship type, evidence, confidence, verification status and decision reason. Similarity or proximity is not proof. Keep uncertain relationships as `needs_review`.

### Phase 6 — Hybrid structure-aware chunking

Do not use fixed-size splitting as the only strategy.

1. Respect document, section, heading and paragraph boundaries.
2. Split long paragraphs at sentence boundaries using spaCy.
3. Count tokens with the Qwen2.5-0.5B tokenizer.
4. Keep small tables intact with title, headers, units and footnotes.
5. Split large tables by row groups and repeat headers.
6. Keep image descriptions, captions and explanatory text linked.
7. Keep maps as structured map records plus a linked descriptive chunk.
8. Keep charts as chart metadata/data plus a linked explanatory chunk.
9. Keep Gantt activities, durations, timeline calibration and bars linked by activity ID.
10. Keep handwritten text linked to its original crop and surrounding context.
11. Use BGE similarity to detect possible topic shifts and related chunks, not to override structure.
12. Create parent-child and related-chunk links.
13. Create evidence groups for cross-page reasoning without erasing original page/chunk IDs.
14. Never silently truncate evidence.

Initial settings to test:
- Target 500 Qwen tokens.
- Overlap 50 tokens.
- Compare 400, 500, 600 and 800 token configurations.

Every chunk stores chunk ID, document ID, heading path, page numbers, source element IDs, related IDs, type, token count, exact content, parent/child IDs and chunking configuration version.

### Phase 7 — Atomic fact extraction (S-R-O)

Use Qwen2.5-0.5B-Instruct to extract atomic facts from verified chunks/evidence groups.

Record:
- Subject.
- Relation.
- Object.
- Attributes.
- Date/time.
- Numeric value and unit.
- Source chunk IDs.
- Source element IDs.
- Source page numbers.
- Verification status.

Prefer one independently checkable claim per fact. Validate each fact against original evidence. Uncertain facts must not be used for approved Q&A until reviewed.

For charts/maps/Gantt:
- Store observed labels and explicit relationships as facts.
- Keep measured/estimated values marked as such.
- Do not turn visual proximity into a relationship.
- Do not infer a route, dependency, cause or timeline value without sufficient evidence.

## 8. Five-stage Q&A generation with different user perspectives

Use Qwen2.5-0.5B-Instruct with separate prompts and log the prompt version for every generation.

### Five stages

1. **Direct Q&A:** Explicit statements and single facts.
2. **Indirect Q&A:** Relationships explicitly established by the evidence.
3. **Attribute Q&A:** Names, properties, dates, locations, quantities, units and specifications.
4. **Combined Q&A:** Questions requiring two or more related facts.
5. **Cross-page Q&A:** Questions requiring verified evidence from multiple pages/chunks.

### 8.1 Different question perspectives and intents

For every evidence group, consider all question types that the PDF actually supports:

| Intent | Example |
|---|---|
| Who | Who is responsible for the activity? |
| What | What does the document describe? |
| Where | Where is the facility or feature located? |
| When | When does the activity occur? |
| Why / purpose | Why was the system introduced? Only if the source states why |
| How | How does the described process work? |
| How many / how much | What duration, quantity, capacity or percentage is stated? |
| Which | Which activity, component, location or method is specified? |
| Definition | How does the PDF define the term? |
| Explanation | Explain the concept in plain language using only PDF evidence. |
| Sequence | What are the stated steps and their order? |
| Attribute | What are the specifications, properties or dimensions? |
| Comparison | How do A and B differ according to the PDF? |
| Similarity | What characteristics do A and B share? |
| Cause/effect | What cause or consequence does the document explicitly state? |
| Condition | Under what condition does the rule apply? |
| Exception/limitation | What exceptions or constraints are mentioned? |
| Table lookup | What value appears at a given row/column? |
| Chart interpretation | What do the axes, units, legend and series show? |
| Map interpretation | What labels, features, symbols or explicitly shown routes appear on the map? |
| Gantt schedule | What is the activity duration or visually verified timeline position? |
| Cross-section | How does a later section explain an earlier statement? |
| Cross-page | Which facts on different pages are connected? |
| Practical interpretation | What does the stated information mean in the document's context, without adding outside assumptions? |

Do not generate unsupported why, cause, dependency, geographic, trend or comparison questions.

### 8.2 Different user wording and understanding

Generate useful question forms that represent how different people may ask:

- Formal/technical wording.
- Plain-language wording.
- Short conversational wording.
- Detailed explanatory wording.
- Beginner-level questions.
- Intermediate relationship questions.
- Advanced technical questions.
- Multi-part questions.
- Questions using synonyms or alternate phrasing.
- Questions referring to an entity by a clear name or established context.
- Questions focused on a table, chart, map, diagram or schedule.
- Questions that connect an early-page statement with later-page details.

Example evidence: “The facility manufactures industrial pumps at the Chennai plant.”

Potential variants:
- What does the Chennai plant manufacture?
- Which products are made at the Chennai facility?
- What is produced at the plant in Chennai?
- Can you explain the manufacturing activity described for the Chennai plant?

These are wording variants of one intent, not four independent facts. Store a shared `intent_id` and `evidence_group_id`. Retain useful variants but avoid generating many trivial paraphrases merely to inflate the dataset.

### 8.3 Question planning and coverage matrix

Before generation:
1. Build an inventory of verified facts, entities, attributes, table cells/relationships, image labels and cross-page links.
2. Build a matrix of supported question intents and user perspectives.
3. Mark each intent `not_attempted`, `candidate_generated`, `covered`, `needs_review` or `not_supported`.
4. Generate candidates for uncovered supported intents.
5. Validate every candidate against exact evidence.
6. Continue until supported intents are covered or generation stops making useful progress.

Do not mark an intent covered merely because a candidate was generated. It is covered only after a useful candidate passes validation.

### 8.4 Coverage-driven maximum generation

There is no universal maximum Q&A count for an arbitrary PDF. It depends on the number of distinct facts, relationships, tables, figures, charts, maps and schedule items.

Implement:
- `max_total_candidates: null` by default.
- Configurable generation batch size.
- Configurable maximum generation rounds per evidence unit.
- Configurable no-new-candidate rounds before stopping.
- Model context-aware input/output token limits.
- Optional user-defined global budget, disabled by default.

Generation loop:
1. Select an evidence group with uncovered supported intents.
2. Generate a batch.
3. Parse and schema-validate.
4. Verify answers against cited evidence.
5. Check clarity, completeness and duplicates.
6. Add only useful distinct candidates.
7. Update coverage only after PASS.
8. Continue with remaining intents.
9. Stop when evidence coverage is exhausted or no new valid candidates appear for the configured number of rounds.
10. If a safety limit is reached first, mark `generation_incomplete` and allow a later resumed run.

Do not use a fixed quota such as five Q&A per chunk or ten per page. A rich chunk may support many questions; a short chunk may support only one or none.

### 8.5 Complete answer policy

Every answer must:
- Be a complete, grammatically correct sentence or concise set of sentences.
- Answer all parts of the question.
- Include relevant names, dates, values, units and context.
- Explain relationships where required.
- Preserve source qualifications and uncertainty.
- Avoid unsupported detail or outside knowledge.
- Avoid one-word or fragment answers when a full sentence is appropriate.
- Include source page, chunk, fact and element IDs in metadata.

Completeness does not mean adding filler.

## 9. Q&A judging, repair and deduplication

Use Qwen2.5-0.5B as a preliminary judge, not the sole authority. The same model generating and judging may share errors.

Evaluate:
1. Evidence support/entailment.
2. Factual correctness.
3. Answer completeness.
4. Question clarity and answerability.
5. Relevance and usefulness.
6. Numeric/date/unit accuracy.
7. Cross-page relationship validity.
8. Provenance correctness.
9. Whether paraphrases are useful rather than redundant.
10. Whether the PDF lacks enough information.

Statuses:
- `PASS`: supported, correct, complete and structurally valid.
- `REJECT`: unsupported, incorrect, contradictory, duplicate or unusable.
- `REVIEW`: ambiguous, uncertain OCR, questionable relationship or evaluator disagreement.
- `INSUFFICIENT_EVIDENCE`: the PDF does not contain enough evidence.

Deterministic checks must verify source IDs, page numbers, required fields, numeric/date/unit consistency where comparable, JSON schema and non-empty complete answers.

Repair JSON only when intended content is unambiguous. Never invent evidence during repair. Deduplicate exact and normalized duplicates; use embeddings to find possible semantic duplicates, then compare intent, answer and evidence. Preserve meaningful variants and keep rejected/review records for audit.

## 10. Unseen-question and generalization evaluation

This is mandatory. It tests whether the dataset supports different users and question phrasings rather than merely repeating the training prompts.

Create a held-out evaluation set that is not included in training. Include:
- Independently written paraphrases.
- Conversational and plain-language questions.
- Formal and technical questions.
- Beginner, intermediate and advanced questions.
- Questions with synonyms and alternate entity references.
- Multi-part and multi-hop questions.
- Table questions with alternate row/column wording.
- Chart questions about axes, units, legends and series.
- Map questions about labels, legends and explicitly shown features.
- Gantt questions about activities, durations, milestones and verified bar positions.
- Cross-page questions.
- False-premise questions.
- Questions whose answers are absent from the PDF.
- Ambiguous questions that should be clarified or abstained from.

For every test question, store expected answer or abstention, gold source pages/elements/chunks, intent, difficulty and single-hop/multi-hop label.

Measure:
- Answer correctness against source evidence.
- Evidence/source selection accuracy where applicable.
- Completeness.
- Numeric/date/unit exactness.
- Unsupported-claim rate.
- Correct abstention rate.
- Results by intent, modality and difficulty.
- Performance on unseen paraphrases.
- Error rate for OCR, handwriting, tables, charts, maps and Gantt schedules separately.

Do not use the same Qwen model as the only creator and grader of the test set. Manually author/review a meaningful test sample. Keep held-out test questions out of training and validation to prevent leakage.

## 11. Train/validation export

Create the approved master dataset before splitting. Recommended initial split:
- 85% train.
- 15% validation.

Prevent leakage:
- Keep paraphrases of one intent together.
- Keep questions from the same fact/evidence group together where practical.
- Keep closely related cross-page evidence groups together.
- Keep held-out generalization questions out of train and validation.
- Use a fixed seed and persist assignments.

Example SFT JSONL:

```json
{"messages":[{"role":"user","content":"Where is the facility located?"},{"role":"assistant","content":"The facility is located in Chennai."}]}
```

Keep full provenance, evaluation status and evidence metadata in the master dataset/database even if the SFT record contains only messages.

## 12. SQLite storage and restart-after-interruption

SQLite is the authoritative state store. Use tables such as:
- `documents`
- `pages`
- `page_regions`
- `elements`
- `assets`
- `tables`
- `table_cells`
- `handwriting_regions`
- `maps`
- `map_features`
- `charts`
- `chart_axes`
- `chart_series`
- `gantt_schedules`
- `gantt_activities`
- `timeline_ticks`
- `milestones`
- `relationships`
- `chunks`
- `facts`
- `question_intents`
- `qa_candidates`
- `qa_evaluations`
- `evidence_coverage`
- `generalization_tests`
- `stage_runs`
- `work_items`
- `checkpoints`
- `errors`
- `exports`

Every work item stores stable ID, document hash, stage, input hash, configuration/prompt/model version, status, attempt count, timestamps, output reference and error information.

### Idempotency

Derive stable work-item IDs from document hash, stage, source IDs and relevant configuration. Use unique constraints. Reuse a completed result only when input, model revision, prompt hash and configuration match. If they change, create a new version and preserve the old result.

### Atomic persistence

For every page/table/image/map/chart/Gantt activity/chunk/fact/Q&A batch:
1. Write output to a temporary file.
2. Flush and close it.
3. Atomically replace the target file.
4. Commit related SQLite records in a transaction.
5. Mark the work item completed only after durable output exists.

### Restart procedure

On startup:
1. Validate PDF hash and configuration.
2. Open and integrity-check SQLite.
3. Find work items left `running`.
4. Check whether output was fully committed.
5. Re-run only incomplete/uncommitted work.
6. Skip valid completed work.
7. Continue from the earliest incomplete dependency.
8. Rebuild progress from database state.

A crash during one Q&A batch must not lose earlier committed batches. A crash during one page must not force all completed pages to be extracted again. Checkpoint after each committed unit and at stage boundaries. SQLite work-item records, not a single `last_page` number, are authoritative.

## 13. CPU/RAM management

- Begin with one page per OCR work item.
- Use small image sizes suitable for the local model; retain originals.
- Load SmolVLM only for visual tasks, then unload it.
- Load TrOCR only for handwriting tasks, then unload it.
- Load BGE only for embedding batches, then unload it.
- Load Qwen for fact/Q&A/judge tasks and reuse sequentially.
- Do not run all models concurrently.
- Store embeddings on disk rather than retaining every vector in RAM.
- Configure OCR, embedding, image and generation batch sizes.
- Monitor available memory and stop cleanly at a safety threshold.
- Release model references and run garbage collection between stages; do not assume Windows immediately returns all memory.
- Test model inference on representative crops before full-document processing.

## 14. Configuration

Create `config/pipeline.yaml`:

```yaml
project:
  name: pdf_to_qa
  offline_mode: true
  device: cpu
  python_version: "3.11"

paths:
  input_pdf: "input/original.pdf"
  database: "database/pipeline.sqlite3"
  models_dir: "models"
  output_dir: "data"

models:
  qwen:
    path: "models/qwen2.5-0.5b-instruct"
    device: cpu
  vision:
    path: "models/smolvlm2-256m"
    device: cpu
  embeddings:
    path: "models/bge-small-en-v1.5"
    device: cpu
  handwriting:
    enabled: false
    path: "models/trocr-small-handwritten"
    device: cpu

chunking:
  target_tokens: 500
  overlap_tokens: 50
  experimental_sizes: [400, 500, 600, 800]

generation:
  generation_batch_size: 4
  max_total_candidates: null
  max_generation_rounds_per_evidence_unit: 10
  no_new_candidate_rounds_to_stop: 2
  max_retries_per_batch: 2
  max_paraphrase_variants_per_intent: 3
  require_complete_sentence: true
  coverage_driven: true

dataset:
  train_fraction: 0.85
  validation_fraction: 0.15
  random_seed: 42

execution:
  cpu_only: true
  page_batch_size: 1
  ocr_batch_size: 1
  embedding_batch_size: 8
  load_one_model_at_a_time: true
  resume: true
```

These are initial settings, not guaranteed optimal values. Validate model context limits and RAM use. A generation-round limit is a safety control, not a per-chunk Q&A quota. If reached before coverage is complete, mark the evidence group incomplete and allow continuation later.

## 15. Testing plan

Before full-document processing, use a representative sample containing:
1. Normal native text.
2. Native PDF table.
3. Scanned page.
4. Printed diagram and caption.
5. Handwritten note or annotation.
6. Map with labels and legend.
7. Chart with axes, ticks and legend.
8. Gantt chart with activity rows, timeline grid and milestones.
9. Multi-page table.
10. First-page statement explained on a later page.
11. Technical terminology.
12. Contradictory or qualifying statements.
13. A question whose answer is absent from the PDF.

Test:
- Extraction fidelity.
- Table row/column integrity.
- OCR and handwriting recognition quality.
- Map label/legend/feature extraction.
- Chart axes, legend and series association.
- Gantt activity-to-row alignment.
- Timeline grid calibration and bar start/end detection.
- Milestone detection.
- Relationship mapping.
- Chunk boundaries and token counts.
- Fact provenance.
- Five-stage Q&A generation.
- Question-intent coverage and wording diversity.
- Complete answers.
- Duplicate/variant grouping.
- Unseen-question evaluation.
- Correct abstention.
- Train/validation/test leakage.
- Stop/restart behavior.
- No duplicate records after restart.
- CPU and memory behavior.

Include a forced-interruption test: stop the process mid-stage, restart it, and verify completed work is reused while only incomplete work is retried.

## 16. Final outputs

```text
data/
  extracted/
  verified/
  relationships/
  chunks/
  facts/
  question_intents/
  qa_candidates/
    direct.jsonl
    indirect.jsonl
    attribute.jsonl
    combined.jsonl
    cross_page.jsonl
    perspective_variants.jsonl
  evaluation/
    pass.jsonl
    reject.jsonl
    review.jsonl
    insufficient_evidence.jsonl
    generalization_test.jsonl
  final/
    approved_qa.jsonl
    train.jsonl
    validation.jsonl
    test_questions.jsonl

reports/
  extraction_report.json
  handwriting_report.json
  map_report.json
  chart_report.json
  gantt_report.json
  relationship_report.json
  chunk_report.json
  qa_coverage_report.json
  generalization_report.json
  final_quality_report.json
```

## 17. Final quality and coverage report

Report:
- Input PDF hash and page count.
- Pages completed, failed and needing review.
- Native text, OCR, handwriting, tables, images, maps, charts and Gantt schedules extracted.
- Extraction verification counts by modality.
- OCR confidence and handwriting review counts.
- Map labels, legends, features and uncertain relationships.
- Chart axes, legends, series and extracted/estimated values.
- Gantt activities, durations, timeline calibration, bar positions and milestones.
- Relationships by type and verification status.
- Chunks by type and token distribution.
- Atomic facts by verification status.
- Candidate Q&A counts by five stages and perspective.
- Unique question intents and wording variants.
- PASS / REJECT / REVIEW / INSUFFICIENT_EVIDENCE counts.
- Duplicate candidates and retained variants.
- Approved Q&A total.
- Supported intent coverage and uncovered intents.
- Incomplete evidence groups and stop reasons.
- Unseen-question evaluation results by intent and modality.
- Unsupported-answer and abstention rates.
- Train, validation and test counts.
- Model revisions, prompt hashes and package versions.
- Failed, interrupted and skipped work.
- Manual-review requirements and known limitations.

## 18. Implementation order for the coding agent

Implement incrementally:

1. Inspect the repository and existing files; do not overwrite user work.
2. Create project structure, `AGENT.md`, `requirements.txt` and configuration.
3. Create the uv environment and verify compatible CPU dependencies.
4. Run package import/version and CPU smoke tests.
5. Implement SQLite schema, stable IDs, work-item tracking and resume logic first.
6. Implement PDF inventory and native text extraction.
7. Add scanned-page OCR and table extraction; verify Windows/Paddle compatibility.
8. Add image and diagram extraction.
9. Add handwriting crop detection and optional local TrOCR testing.
10. Add map extraction and label/legend/feature relationships.
11. Add chart extraction, axis/legend/series detection and verification.
12. Add Gantt activity extraction, timeline calibration and bar-boundary detection.
13. Add unified storage and cross-page relationship mapping.
14. Add hybrid chunking and Qwen tokenizer accounting.
15. Add atomic fact extraction.
16. Add question-intent planning, perspective diversity and coverage tracking.
17. Add five-stage Q&A generation.
18. Add judging, deterministic validation, repair and deduplication.
19. Add held-out unseen-question evaluation.
20. Add grouped train/validation export.
21. Add interruption/restart tests and final reports.

At every step:
- State which files will be created or changed.
- Do not overwrite existing work without permission.
- Do not install or upgrade packages silently.
- Do not use online APIs or cloud inference.
- Do not claim a stage works until its tests pass.
- Preserve all source evidence and provenance.
- Stop and report incompatible dependencies instead of inventing a workaround.

## 19. Definition of success

The pipeline is successful when it:
- Extracts supported PDF modalities with traceable provenance.
- Preserves table structure and text/image/caption relationships.
- Recognizes supported handwriting and flags uncertain content.
- Represents maps with labels, legends and verified visual relationships.
- Extracts chart axes, legends, series and values with uncertainty preserved.
- Extracts Gantt activities and durations, and detects bar start/end positions only when timeline calibration is reliable.
- Connects verified facts across sections and pages.
- Generates diverse, useful Q&A across five stages without a fixed per-chunk quota.
- Covers as many supported question intents as practical.
- Produces complete, accurate, evidence-supported answers.
- Detects duplicates while retaining meaningful question variants.
- Evaluates unseen question wording and perspectives without data leakage.
- Abstains when the PDF lacks evidence.
- Resumes safely after interruption without losing committed work or duplicating records.
- Produces auditable approved SFT datasets and quality reports.

**Never claim 100% question coverage or 100% extraction/answer accuracy.** The target is measured, continuously improved evidence coverage, modality-specific validation, a low unsupported-answer rate and reliable abstention when the PDF cannot answer.
