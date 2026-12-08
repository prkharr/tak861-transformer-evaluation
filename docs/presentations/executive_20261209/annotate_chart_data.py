"""Add a plain source note to the new chart's self-contained data workbook."""
import io
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from openpyxl import load_workbook
from openpyxl.styles import Font

candidate = Path(sys.argv[1])
with ZipFile(candidate) as package:
    parts = {name: package.read(name) for name in package.namelist()}
names = [name for name in parts if '/embeddings/' in name and name.endswith('.xlsx')]
assert len(names) == 1, names
name = names[0]
book = load_workbook(io.BytesIO(parts[name]))
for sheet in book:
    before = [[cell.value for cell in row] for row in sheet]
    note_row = sheet.max_row + 2
    sheet.cell(note_row, 1, 'Source: reports/experiment_summary.md; established TAK861 development validation results, 24 November 2026.')
    sheet.cell(note_row + 1, 1, 'Measure: Lift at top 10% of patient snapshots. Static LightGBM 2.532829; NLP fusion 2.953506.')
    sheet.column_dimensions['A'].width = 38
    sheet.column_dimensions['B'].width = 28
    for row in sheet:
        for cell in row:
            cell.font = Font(name='Arial', size=11)
    assert before == [[cell.value for cell in row] for row in sheet.iter_rows(max_row=len(before))]
data = io.BytesIO()
book.save(data)
parts[name] = data.getvalue()
temporary = candidate.with_suffix('.annotated.pptx')
with ZipFile(temporary, 'w', ZIP_DEFLATED) as package:
    for name, content in parts.items():
        package.writestr(name, content)
temporary.replace(candidate)
print('Annotated native chart workbook; original data cells preserved.')
