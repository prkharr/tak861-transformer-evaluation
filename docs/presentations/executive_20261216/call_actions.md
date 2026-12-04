# Executive discussion: agreed actions

- Prepare exactly four slides: initial problem; experiments tried; performance including the baseline; and next steps with two implementation paths side by side.
- Keep the presentation simple for a roughly 20-minute conversation with about 12 participants. Spend most discussion time on experiments and next steps (slides 2 and 4).
- Present on 16 December 2026, as inferred from the meeting's scheduling discussion and December context. The transcript itself says “the 16th.”
- Recommend testing engineered features in the current AutoML workflow first. Present deep-learning AutoML as the second path, with room for the team's views on both.
- Retain the detailed presentation as a separate backup; do not add it as an appendix to the four-slide version.
- Report any challenger progress before the presentation if results become available. Current challenger metrics remain pending; do not imply that it has been run or improved performance.
- Keep verification of the reported production lift as a separate future activity requiring comparable scores, evaluation keys and training provenance.

## Evidence and wording checks

- Use the [established experiment summary](../../../reports/experiment_summary.md): static development LightGBM Lift@10% of 2.532829 versus NLP Fusion of 2.953506, approximately 16.6% relative improvement on the same development validation rows.
- Explain the review-capacity meaning: 337 versus 289 positive snapshots within the same 6,797 selected snapshots. These are patient-date records, not additional unique patients.
- Label this as development evidence: validation informed checkpoint selection, and TEST is not currently scored. Both model architecture and input information changed, so the improvement is not an isolated feature-only effect.
- Do not describe the control as a verified production replica or claim that production's reported lift of about 4.59 has been beaten. The proposed feature-first pilot must establish its own benefit.
- Keep the timing comparison separate: 2.059567 to 2.445188 uses its own matched fixed-tree control; it does not exceed the stronger 2.532829 static control.
- Ask the team to agree pilot success criteria, including the review capacity, evaluation population and comparison protocol. No numerical pass threshold or delivery commitment was agreed in the transcript.

## Transcript completeness

- No major presentation action appears to be missing from the supplied excerpt, which runs from 0:03 to 8:52. Completeness beyond the excerpt cannot be confirmed.
- “Please don't feel…” is interrupted around 2:36–2:49; the following comments still make the request to avoid excessive detail clear.
- “TA KS 61,” “top 10% left,” and several speaker names appear to be transcription errors. Use TAK861 and Lift@10%; do not rely on uncertain name transcriptions.
- “Marmot” / “MDK” and the possible code migration need confirmation. Treat that discussion as a possibility, not an agreed integration commitment.
- Holiday and leave discussion does not change the presentation actions.
