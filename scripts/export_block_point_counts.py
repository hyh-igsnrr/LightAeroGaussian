"""Export per-block Gaussian point counts to an Excel workbook."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterable
from xml.sax.saxutils import escape

import torch
from torch._subclasses.fake_tensor import FakeTensorMode


GRID_RE = re.compile(r"grid_(\d+)_(\d+)\.pt$")


def excel_col(index: int) -> str:
    name = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(ord("A") + remainder) + name
    return name


def cell_ref(row: int, col: int) -> str:
    return f"{excel_col(col)}{row + 1}"


def sheet_xml(rows: Iterable[Iterable[object]]) -> str:
    sheet_rows = []
    for r_idx, row in enumerate(rows):
        cells = []
        for c_idx, value in enumerate(row):
            ref = cell_ref(r_idx, c_idx)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                text = escape("" if value is None else str(value))
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{text}</t></is></c>')
        sheet_rows.append(f'<row r="{r_idx + 1}">{"".join(cells)}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        + "".join(sheet_rows)
        + "</sheetData></worksheet>"
    )


def write_xlsx(path: Path, sheets: list[tuple[str, list[list[object]]]]) -> None:
    workbook_sheets = []
    workbook_rels = []
    content_overrides = [
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    ]

    for idx, (sheet_name, _) in enumerate(sheets, start=1):
        workbook_sheets.append(
            f'<sheet name="{escape(sheet_name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        content_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(content_overrides)
        + "</Types>"
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(workbook_sheets)
        + "</sheets></workbook>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(workbook_rels)
        + "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        for idx, (_, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml(rows))


def point_count(path: Path) -> int:
    with FakeTensorMode():
        data = torch.load(path, map_location="cpu", weights_only=True)
    if "means" not in data:
        raise KeyError(f"{path} does not contain a 'means' tensor")
    return int(data["means"].shape[0])


def parse_grid(path: Path) -> tuple[int | None, int | None]:
    match = GRID_RE.match(path.name)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    gs_pt_root = args.data_root / "gs_pt"
    output = args.output or args.data_root / "block_point_counts.xlsx"
    files = sorted(gs_pt_root.glob("grid_*.pt"), key=lambda p: parse_grid(p))

    rows = [["block", "grid_x", "grid_y", "point_count", "file_size_bytes", "file"]]
    total = 0
    for path in files:
        grid_x, grid_y = parse_grid(path)
        count = point_count(path)
        total += count
        rows.append([path.stem, grid_x, grid_y, count, path.stat().st_size, path.name])
        print(f"{path.name}: {count}")

    expected_total = None
    info_path = args.data_root / "cluster_gaussians_info.json"
    if info_path.exists():
        with info_path.open("r", encoding="utf-8") as f:
            expected_total = json.load(f).get("total_points")

    summary = [
        ["metric", "value"],
        ["data_root", str(args.data_root)],
        ["gs_pt_files", len(files)],
        ["total_points", total],
        ["expected_total_points", expected_total],
        ["matches_expected", total == expected_total if expected_total is not None else ""],
        ["generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(output, [("block_counts", rows), ("summary", summary)])
    print(f"wrote: {output}")


if __name__ == "__main__":
    main()
