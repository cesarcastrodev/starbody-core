"""
Compile `paper/paracelsus_smp_v5_3_report.typ` to PDF using Typst,
copy to workspace root and `smp_local_vault`, and render every page at 150 DPI for visual inspection.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf
import typst

ROOT = Path(__file__).resolve().parent.parent
TYP_PATH = ROOT / "paper" / "paracelsus_smp_v5_3_report.typ"
OUT_PAPER = ROOT / "paper" / "Paracelsus_for_Machines_SMP_v5_3_Report.pdf"
OUT_ROOT = ROOT / "Paracelsus_for_Machines_SMP_v5_3_Report.pdf"
OUT_VAULT = ROOT / "smp_local_vault" / "Paracelsus_for_Machines_SMP_v5_3_Report.pdf"
SCRATCH_DIR = ROOT / "scratch"


def main() -> None:
    typst.compile(str(TYP_PATH), output=str(OUT_PAPER), root=str(ROOT))
    OUT_VAULT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PAPER, OUT_ROOT)
    shutil.copy2(OUT_PAPER, OUT_VAULT)

    for old_png in SCRATCH_DIR.glob("pdf_report_page_*.png"):
        old_png.unlink()

    doc = pymupdf.open(str(OUT_PAPER))
    print(f"PDF compiled: {OUT_PAPER} ({OUT_PAPER.stat().st_size} bytes, {len(doc)} pages)", flush=True)
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150)
        png_path = SCRATCH_DIR / f"pdf_report_page_{idx}.png"
        pix.save(str(png_path))
        print(f"Rendered page {idx}/{len(doc)} -> {png_path}", flush=True)
    doc.close()


if __name__ == "__main__":
    main()
