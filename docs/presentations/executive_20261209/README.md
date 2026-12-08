# Executive discussion, 9 December 2026

The user confirmed the meeting date and requested six slides with no speaker notes. This update uses the previous executive deck's native chart, visual style and four-topic structure, with the cover and Open Discussion shown in the user's revised deck.

1. Deep Learning / AutoML Improvement Proof of Concept
2. Initial problem: improve the prioritisation process through richer inputs and less manual work
3. Four experiment groups, with synthetic examples of their inputs
4. Development performance: static LightGBM versus NLP fusion
5. Two implementation paths, with current AutoML augmentation preferred first
6. Open Discussion

Only the supplied call through 14:41 informed the changes. The later discussion concerns another workstream. Automation, effort reduction and turnaround improvements remain proposed pilot outcomes, not measured benefits. The performance values are unchanged. No new project-data run is represented.

[Call actions](call_actions.md) maps the update to the discussion. [Evidence](evidence.json) records factual provenance, example calculations and the Claude review. The [prior four-slide deck](../../../reports/presentations/TAK861_Executive_20261216.pptx) remains unchanged as history; its inferred meeting date has been superseded by the user's confirmation.

## Build and validation

Copy `build_executive.mjs` and `annotate_chart_data.py` into a private build folder. Link its `node_modules` to the bundled presentation runtime. Set `PRESENTATIONS_SKILL_DIR`, `RUNTIME_PYTHON`, `RUNTIME_NODE_MODULES` and `REFERENCE_PPTX` (the previous executive deck), then syntax-check and run the builder with the bundled Node executable. Use a new `DECK_FILENAME` for each build revision.

The finalizer checks six slides, Arial font consistency, package integrity, native table ownership on slide 3, the native chart and embedded workbook on slide 4, and successful import. Every final slide was re-imported, rendered and inspected individually. `validation.json` is the file-validation receipt; `content_validation.json` verifies numbers, empty notes and requested content. The user explicitly requested no speaker notes, so evidence is retained in this documentation rather than notes.

The final file opened in native PowerPoint without a repair prompt. PowerPoint showed six slides, the revised cover title, the 9 December date and an empty cover notes pane. All six slides were inspected from final-file renders; full native chart editing and slideshow navigation were not re-tested in this revision.
