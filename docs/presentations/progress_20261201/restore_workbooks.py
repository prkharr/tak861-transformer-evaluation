"""Preserve the source deck's embedded chart workbooks across Artifact Tool export."""
import copy
import io
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font

source, candidate = map(Path, sys.argv[1:])
ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
with ZipFile(source) as z:
    original = {n: z.read(n) for n in z.namelist()}
with ZipFile(candidate) as z:
    edited = {n: z.read(n) for n in z.namelist()}
charts = [n for n in original if "/charts/" in n and n.endswith(".xml")]
for name in charts:
    src, dst = ET.fromstring(original[name]), ET.fromstring(edited[name])
    assert src.xpath("//c:v/text()", namespaces=ns) == dst.xpath("//c:v/text()", namespaces=ns), name
    external = src.find("c:externalData", ns)
    assert external is not None, name
    assert dst.find("c:externalData", ns) is None, name
    dst.append(copy.deepcopy(external))
    edited[name] = ET.tostring(dst, xml_declaration=True, encoding="UTF-8", standalone=True)
    rel = str(Path(name).parent / "_rels" / (Path(name).name + ".rels")).replace("\\", "/")
    assert rel in original
    edited[rel] = original[rel]
for name, data in original.items():
    if name.startswith("ppt/embeddings/"):
        # Keep source cell values/formulas, add the missing explicit deck font
        # and a source note outside the plotted ranges.
        book = load_workbook(io.BytesIO(data))
        for sheet in book:
            for row in sheet:
                for cell in row:
                    cell.font = Font(name="Arial", size=11)
            sheet.cell(sheet.max_row + 2, 1, "Source: TAK861 development benchmark, stakeholder report dated 24 November 2026. Original embedded chart data retained.").font = Font(name="Arial", size=11)
            sheet.column_dimensions['A'].width = 42
            sheet.column_dimensions['B'].width = 24
        buf = io.BytesIO()
        book.save(buf)
        edited[name] = buf.getvalue()
types = "{http://schemas.openxmlformats.org/package/2006/content-types}"
src_types = ET.fromstring(original["[Content_Types].xml"])
dst_types = ET.fromstring(edited["[Content_Types].xml"])
for item in src_types:
    if item.tag == types + "Default" and item.get("Extension") == "xlsx":
        if not any(n.get("Extension") == "xlsx" for n in dst_types):
            dst_types.append(copy.deepcopy(item))
edited["[Content_Types].xml"] = ET.tostring(dst_types, xml_declaration=True, encoding="UTF-8", standalone=True)
temporary = candidate.with_suffix(".restored.pptx")
with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
    for name, data in edited.items():
        z.writestr(name, data)
temporary.replace(candidate)
print(f"Preserved original workbooks and verified values for {len(charts)} charts")
