"""d4_brazil_pnad.py — Manifest §9: Brazil PNAD/PNADC from the IBGE FTP.

MVW: PNAD 1981, 1990, 2001 (reweighted series), 2014 + PNADC 2023 visita 1.
Fixed-width data + dictionary/layout files both taken (layouts are essential).

Zips/files -> data/raw/_zips/bra/; unzipped -> data/raw/bra/{survey}{year}/.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from d0_manifest import add_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ZIPS = ROOT / "data" / "raw" / "_zips" / "bra"
RAW = ROOT / "data" / "raw" / "bra"
ZIPS.mkdir(parents=True, exist_ok=True)

FTP = "https://ftp.ibge.gov.br/Trabalho_e_Rendimento"
ANUAL = f"{FTP}/Pesquisa_Nacional_por_Amostra_de_Domicilios_anual/microdados"
CONT = (f"{FTP}/Pesquisa_Nacional_por_Amostra_de_Domicilios_continua/Anual/"
        "Microdados/Visita/Visita_1")

# (survey, year, url, unzip?)
TARGETS = [
    ("pnad", 1981, f"{ANUAL}/1981/Dados.zip", True),
    ("pnad", 1981, f"{ANUAL}/1981/Documentacao.zip", True),
    ("pnad", 1990, f"{ANUAL}/1990/PND1990N.DAT", False),
    ("pnad", 1990, f"{ANUAL}/1990/PND90DOC.doc", False),
    ("pnad", 2001, f"{ANUAL}/reponderacao_2001_2012/PNAD_reponderado_2001.zip", True),
    ("pnad", 2014, f"{ANUAL}/2014/Dados_20170323.zip", True),
    ("pnad", 2014, f"{ANUAL}/2014/Dicionarios_e_input_20170323.zip", True),
    ("pnadc", 2023, f"{CONT}/Dados/PNADC_2023_visita1_20250822.zip", True),
    ("pnadc", 2023,
     f"{CONT}/Documentacao/dicionario_PNADC_microdados_2023_visita1_20241220.xls",
     False),
]


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached {dest.name}")
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "gfp/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r, dest.open("wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED {url}: {e}", file=sys.stderr)
        if dest.exists():
            dest.unlink()
        return False
    print(f"  {dest.name}: {dest.stat().st_size / 1e6:.1f} MB")
    return True


def main() -> None:
    ok = err = 0
    for survey, year, url, unzip in TARGETS:
        fname = url.rsplit("/", 1)[1]
        print(f"{survey.upper()} {year}: {fname}")
        dest_dir = RAW / f"{survey}{year}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        landing = (ZIPS if fname.lower().endswith(".zip") else dest_dir) / fname
        if not download(url, landing):
            err += 1
            continue
        if unzip and fname.lower().endswith(".zip"):
            with zipfile.ZipFile(landing) as z:
                z.extractall(dest_dir)
        add_row("BRA", survey.upper(), year, landing, url, "public", "landed",
                fname)
        ok += 1
    print(f"done: {ok} ok, {err} failed")
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
