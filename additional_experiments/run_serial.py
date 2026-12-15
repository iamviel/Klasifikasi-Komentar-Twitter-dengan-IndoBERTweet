"""Antrian opsional. Tanpa --latih, hanya tampilkan daftar eksperimen."""
import argparse
import asyncio
from pathlib import Path
import re
import sys

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metode", choices=["03_original", "04_smote"])
    parser.add_argument("run")
    parser.add_argument("--latih", action="store_true")
    args = parser.parse_args()
    if args.run.lower() == "run_01" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run):
        parser.error("Gunakan nama run baru, misalnya run_02.")
    root = Path(__file__).resolve().parents[1]
    if args.latih and Path(sys.prefix).resolve() != (root / "venv").resolve():
        parser.error("Jalankan dengan venv proyek ini. Lihat README.md untuk perintahnya.")
    if sys.platform == "win32":
        # Jupyter memakai add_reader untuk komunikasi dan penutupan kernel.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    folder = root / args.metode
    daftar = sorted((folder / "notebook").glob("E*.ipynb"))
    if len(daftar) != 12:
        raise ValueError("Daftar notebook belum lengkap.")
    for path in daftar:
        hasil = folder / "outputs" / path.name[:3] / args.run
        if (hasil / "results.json").exists():
            print(path.name, "sudah selesai")
            continue
        if hasil.exists():
            raise FileExistsError(f"Run sebelumnya belum lengkap di {hasil}. Gunakan nama lain.")
        print(path.name, args.run, flush=True)
        if not args.latih:
            continue
        # Ubah parameter di memori saja. Notebook yang disimpan di disk tetap sama.
        book = nbformat.read(path, as_version=4)
        cells = [c for c in book.cells if "parameter" in c.metadata.get("tags", [])]
        if len(cells) != 1:
            raise ValueError("Sel parameter tidak ditemukan.")
        cell = cells[0]
        source, count = re.subn(r'(?m)^RUN_TAG = .*$', f'RUN_TAG = "{args.run}"', cell.source)
        source, enabled = re.subn(r'(?m)^JALANKAN_TRAINING = .*$', "JALANKAN_TRAINING = True", source)
        if count != 1 or enabled != 1:
            raise ValueError("Periksa sel parameter.")
        cell.source = source
        # Setiap pemanggilan execute memiliki kernel sendiri dan menutupnya setelah selesai.
        client = NotebookClient(book, kernel_name="indobertweet_mandiri", timeout=None)
        client.execute(cwd=str(root))
        if not (hasil / "results.json").is_file():
            raise RuntimeError(f"Hasil belum tersimpan untuk {path.name}.")
        print("Selesai", path.name, flush=True)


if __name__ == "__main__":
    main()
