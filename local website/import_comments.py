"""Pembacaan file komentar untuk web lokal."""
import codecs
import csv
import io
from itertools import islice


MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_ROWS = 10_000
DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t"}


def _detect_delimiter(text):
    sample = text[:65536]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        # Baris pertama tetap berguna jika sampel berakhir di tengah satu field.
        def width(delimiter):
            records = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
            return len(next((row for row in islice(records, 20) if row), []))

        return max(DELIMITERS.values(), key=width)


def parse_file(raw, kind, header=True, delimiter="auto", *, comments_only=False):
    if kind not in {"csv", "tsv", "txt"} or delimiter not in {"auto", *DELIMITERS}:
        raise ValueError("Pilih file CSV, TSV, atau TXT dan pemisah yang tersedia.")
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("Ukuran file maksimum 5 MB.")
    encoding = "utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeError as error:
        raise ValueError("Simpan file sebagai UTF-8 atau UTF-16 dengan BOM.") from error
    if "\x00" in text:
        raise ValueError("File berisi data biner. Gunakan file teks UTF-8 atau UTF-16 dengan BOM.")

    records = []
    if kind == "txt":
        columns = ["Komentar"]
        for line, value in enumerate(io.StringIO(text, newline=None), 1):
            value = value.rstrip("\n")
            if value.strip():
                records.append({"line": line, "values": [value]})
                if len(records) > MAX_ROWS:
                    raise ValueError("Maksimum 10.000 komentar per file.")
    else:
        separator = DELIMITERS.get(delimiter)
        if separator is None:
            separator = "\t" if kind == "tsv" else _detect_delimiter(text)
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
        columns = None
        line = 1
        try:
            for values in reader:
                start, line = line, reader.line_num + 1
                if not values:
                    continue
                if comments_only and len(values) != 1:
                    raise ValueError(f"Gunakan satu kolom komentar. Baris {start} berisi {len(values)} kolom.")
                if columns is None:
                    if len(values) > 256:
                        raise ValueError("File melebihi 256 kolom. Periksa pemisah kolom.")
                    columns = [f"Kolom {i}" for i in range(1, len(values) + 1)]
                    if comments_only:
                        columns = ["Komentar"]
                        if values[0].strip().casefold() == "komentar":
                            continue
                    elif header:
                        columns = [v.strip() or fallback for v, fallback in zip(values, columns)]
                        continue
                if len(values) != len(columns):
                    raise ValueError(f"Baris {start} berisi {len(values)} kolom, seharusnya {len(columns)}. Periksa pemisah dan tanda petik.")
                records.append({"line": start, "values": values})
                if len(records) > MAX_ROWS:
                    raise ValueError("Maksimum 10.000 komentar per file.")
        except csv.Error as error:
            raise ValueError(f"Format pada baris {line} tidak terbaca. Periksa tanda petik dan panjang kolom.") from error
    if not records:
        if comments_only:
            raise ValueError("File belum berisi komentar.")
        raise ValueError("File tidak berisi baris data. Periksa isi file atau pengaturan judul kolom.")
    return {"columns": columns, "records": records}
