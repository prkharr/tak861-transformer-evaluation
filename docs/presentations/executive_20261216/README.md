# Four-slide executive discussion

Prepared 4 December 2026 for the planned 16 December conversation. The meeting date is inferred from the supplied transcript's December scheduling discussion.

- **Slide 1 — Initial problem:** a more useful patient shortlist at the same review capacity.
- **Slide 2 — Experiments:** monthly counts, static fusion, NLP fusion and timing features, expressed as simple questions.
- **Slide 3 — Performance:** the development static control versus NLP fusion, with scope and limitations visible.
- **Slide 4 — Next steps:** two implementation paths; adding features to current AutoML is preferred first.

Allow approximately 2 / 6 / 3 / 7 minutes respectively, leaving two minutes of buffer. Speaker notes hold experiment details and talking points. The [prior 23-slide report](../../../reports/presentations/TAK861_Progress_20261201.pptx) is the reference and separate backup; it is not appended to the four-slide deck.

The [evidence index](evidence.json) traces the figures, reference slides and wording review. [Call actions](call_actions.md) records the requested changes and transcript ambiguities. No new project-data experiment or production change was performed.

## Build and checks

Copy `build_executive.mjs` and `annotate_chart_data.py` into a private build directory. Link its `node_modules` to the bundled presentation runtime. Set `PRESENTATIONS_SKILL_DIR`, `RUNTIME_PYTHON`, `RUNTIME_NODE_MODULES` and `REFERENCE_PPTX` (the 1 December deck), then run the builder with the bundled Node executable. Use a new `DECK_FILENAME` for revisions.

Validation checks the four-slide count, dimensions, fonts, source values, native table, native chart workbook, package structure and re-import. Every final slide was rendered and reviewed against the previous deck; an independent content review found no critical issue. `validation.json` is the file-validation receipt.

The final PPTX opened in native PowerPoint without a repair prompt. Its native chart was selectable and **Edit Data** opened the embedded worksheet; the chart's displayed labels were 2.533 and 2.954. A disposable native copy was saved and closed. Full workbook interaction, chart resizing and master-edit propagation were not verified because the embedded Excel child window was not independently exposed to the UI-control interface. The published file remains the unchanged, validated builder output.
