"""Assemble a single Source Data workbook from existing per-panel CSV files."""
from pathlib import Path
import hashlib
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment

ROOT = Path(r'E:\antigravity\melody\ChromaMethyl_BioRender_SourceData')
OUT = Path(r'E:\antigravity\melody\NC_投稿拆分包\Source_Data_ChromaMethyl_NC_v1.xlsx')
MD = OUT.with_suffix('.md')

files = sorted(ROOT.rglob('*.csv'))
wb = Workbook()
ws = wb.active
ws.title = 'README'
ws.append(['ChromaMethyl — Source Data workbook (v1, assembled 2026-11-29)'])
ws.append([])
ws.append(['Sheet', 'Source file', 'Rows', 'Columns'])
rows_meta = []
for f in files:
    rel = f.relative_to(ROOT).as_posix()
    name = rel.replace('/', '__').replace('.csv', '')[:31]
    # make unique if truncated
    base = name; k = 2
    while name in wb.sheetnames:
        name = (base[:28] + f'_{k}')[:31]; k += 1
    df = pd.read_csv(f)
    # cap extremely long sheets? keep all
    wb.create_sheet(name)
    wb[name].append(list(df.columns))
    for row in df.itertuples(index=False):
        wb[name].append([None if pd.isna(v) else v for v in row])
    for c in wb[name][1]:
        c.font = Font(bold=True)
    ws.append([name, rel, len(df), len(df.columns)])
    rows_meta.append((name, rel, len(df), len(df.columns)))

ws.append([])
ws.append(['Note', 'Source files are the per-panel CSVs used by the figure-generation scripts.'])
ws.append(['Note', 'The workbook preserves values; sheet names are flattened from subdirectory/file names.'])
ws.append(['Note', 'Main figure numbering in the NC submission differs from the legacy figure folder names; see NC_投稿拆分包/Figures/README.md.'])
for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical='top')
ws.column_dimensions['A'].width = 36
ws.column_dimensions['B'].width = 80
ws.column_dimensions['C'].width = 10
ws.column_dimensions['D'].width = 10
wb.save(OUT)

h = hashlib.sha256(OUT.read_bytes()).hexdigest()
lines = ['# Source Data workbook', '', f'- File: {OUT}', f'- SHA256: {h}', f'- Sheets: {len(rows_meta)} data sheets + README', '', '| Sheet | Source CSV | Rows | Cols |', '|---|---|---:|---:|']
for n, r, nr, nc in rows_meta:
    lines.append(f'| {n} | {r} | {nr} | {nc} |')
lines += ['', 'Notes:', '- Values are unchanged from the per-panel CSVs.', '- Sheet names flatten the legacy figure folder structure.', '- Current NC figure numbering is mapped in `NC_投稿拆分包/Figures/README.md`.']
MD.write_text('\n'.join(lines), encoding='utf-8')
print('saved', OUT, OUT.stat().st_size, h)
print('sheets', len(rows_meta))
