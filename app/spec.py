"""Parse the label-value content sheet (inputs/content_sheet.xlsx)."""
from __future__ import annotations

import sys
from pathlib import Path

import openpyxl
from openpyxl.utils import get_column_letter

from app.models_change import SpecSheet

SHEET = "Content Sheet - US"
_SKIP_LABELS = {"Field", "Label Information", "Product Overview"}
_SECTION_HEADERS = {
    "Label Information", "Product Overview", "Legal Name & Ingredient Information",
    "Nutrition Information", "Nutrition Values (per serving, as printed)",
}


def _s(v) -> str | None:
    if v is None:
        return None
    t = str(v).strip()
    return t or None


def parse_spec(xlsx_path: str | Path) -> SpecSheet:
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    ws = wb[SHEET] if SHEET in wb.sheetnames else wb.worksheets[0]
    # 2nd workbook: cached formula results (cols D/F are formulas scaled from the col-B basis)
    try:
        wsv = openpyxl.load_workbook(xlsx_path, data_only=True)[ws.title]
    except Exception:
        wsv = ws
    by_basis: dict[str, dict[str, dict[str, str]]] = {}
    basis_cols: list[tuple[str, int]] = []  # (label, amount column index); dv is the next column
    primary = ""
    fields: dict[str, str] = {}
    notes: dict[str, str] = {}
    nutrition: dict[str, dict[str, str]] = {}
    in_nutrition = False

    for row in ws.iter_rows():
        cells = {get_column_letter(c.column): _s(c.value) for c in row if c.column}
        a, b, c = cells.get("A"), cells.get("B"), cells.get("C")
        if a == "Nutrient Composition":
            in_nutrition = True
            for cell in row:
                lbl = _s(cell.value)
                if cell.column >= 2 and lbl:
                    basis_cols.append((lbl, cell.column))
            primary = b or ""
            continue
        if in_nutrition:
            if a and b:
                nutrition[a] = {"amount": b, "dv": c or ""}
                for lbl, col in basis_cols:
                    # col B is read from the formula workbook (as printed); others from cached values
                    src = ws if col == 2 else wsv
                    amt = _s(src.cell(row[0].row, col).value)
                    dv = _s(src.cell(row[0].row, col + 1).value)
                    if amt is None:  # formula never calculated -> unknown, do not invent
                        continue
                    by_basis.setdefault(a, {})[lbl] = {"amount": amt, "dv": dv or ""}
            continue
        if a and a not in _SKIP_LABELS and a not in _SECTION_HEADERS and b:
            fields[a] = b
            if c:
                notes[a] = c
        d, e, f = cells.get("D"), cells.get("E"), cells.get("F")
        if d and e:
            fields[d] = e
            if f:
                notes[d] = f

    return SpecSheet(fields=fields, field_notes=notes, nutrition=nutrition,
                     source=str(xlsx_path), nutrition_by_basis=by_basis,
                     nutrition_primary_basis=primary,
                     portions_selected=fields.get("Portions Selected", ""))


if __name__ == "__main__":
    print(parse_spec(sys.argv[1] if len(sys.argv) > 1 else "inputs/content_sheet.xlsx").model_dump_json(indent=2))
