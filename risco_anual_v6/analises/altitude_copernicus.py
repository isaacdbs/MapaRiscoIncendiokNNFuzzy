import argparse
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.merge import merge
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from rasterio.windows import transform as transform_janela
from scipy import ndimage

RAIZ = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(RAIZ))
from pipeline import r30_base as base

URL = "https://copernicus-dem-30m.s3.amazonaws.com/{nome}/{nome}.tif"
PASSO_DEM = 1.0 / 3600.0
BLOCO = 1024
DILATACAO = 2
MARGEM_GRAUS = 0.002
COSTURA = 10
BORDAS = np.arange(-500.0, 500.05, 0.1)


def nome_tile(lat: int, lon: int) -> str:
    return f"Copernicus_DSM_COG_10_{'S' if lat < 0 else 'N'}{abs(lat):02d}_00_{'W' if lon < 0 else 'E'}{abs(lon):03d}_00_DEM"


def baixar_tile(pasta: Path, lat: int, lon: int, registro: dict) -> Path | None:
    nome = nome_tile(lat, lon)
    destino = pasta / f"{nome}.tif"
    if destino.exists():
        return destino
    if nome in registro["inexistentes"]:
        return None
    parcial = destino.with_name(destino.stem + ".parcial.tif")
    for tentativa in range(5):
        try:
            inicio = time.perf_counter()
            urllib.request.urlretrieve(URL.format(nome=nome), parcial)
            parcial.replace(destino)
            registro["baixados"].append({"tile": nome, "megabytes": round(destino.stat().st_size / 2**20, 1), "segundos": round(time.perf_counter() - inicio, 1)})
            print(f"baixado {nome}: {registro['baixados'][-1]['megabytes']} MB", flush=True)
            return destino
        except urllib.error.HTTPError as erro:
            if erro.code in (403, 404):
                registro["inexistentes"].append(nome)
                return None
            time.sleep(10 * (tentativa + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10 * (tentativa + 1))
    raise SystemExit(f"ERRO download do tile {nome}")


def alinhar(valor: float, para_cima: bool) -> float:
    k = math.ceil(valor / PASSO_DEM - 0.5) if para_cima else math.floor(valor / PASSO_DEM - 0.5)
    return (k + 0.5) * PASSO_DEM


def tiles_necessarios(lon: np.ndarray, lat: np.ndarray) -> set[tuple[int, int]]:
    saida = set()
    for dlat in (-MARGEM_GRAUS, MARGEM_GRAUS):
        for dlon in (-MARGEM_GRAUS, MARGEM_GRAUS):
            pares = np.unique(np.column_stack([np.floor(lat + dlat), np.floor(lon + dlon)]).astype(np.int64), axis=0)
            saida.update((int(a), int(b)) for a, b in pares)
    return saida


def dem_janela(arquivos: list[Path], janela: Window, transform, crs) -> np.ndarray:
    t = transform_janela(janela, transform)
    esquerda, cima = t.c, t.f
    direita, baixo = t.c + janela.width * t.a, t.f + janela.height * t.e
    limites = (alinhar(esquerda - MARGEM_GRAUS, False), alinhar(baixo - MARGEM_GRAUS, False), alinhar(direita + MARGEM_GRAUS, True), alinhar(cima + MARGEM_GRAUS, True))
    usados = []
    for caminho in arquivos:
        with rasterio.open(caminho) as r:
            b = r.bounds
        if b.left < limites[2] and b.right > limites[0] and b.bottom < limites[3] and b.top > limites[1]:
            usados.append(caminho)
    saida = np.full((int(janela.height), int(janela.width)), np.nan, dtype=np.float32)
    if not usados:
        return saida
    mosaico, transform_mosaico = merge([str(p) for p in usados], bounds=limites, res=(PASSO_DEM, PASSO_DEM), nodata=np.nan, dtype="float32")
    reproject(mosaico[0], saida, src_transform=transform_mosaico, src_crs=crs, src_nodata=np.nan, dst_transform=t, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4)
    return saida


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = base.carregar_config(args.config)
    origem = base.professor(cfg, "altitude_professor")
    destino = base.professor(cfg, "altitude")
    relatorio = destino.with_suffix(".json")
    if destino.exists() and relatorio.exists():
        print(f"altitude preenchida ja existe: {destino}")
        return 0
    pasta_dem = Path(cfg["publicos"]["pasta"]) / "copernicus_dem"
    pasta_dem.mkdir(parents=True, exist_ok=True)
    destino.parent.mkdir(parents=True, exist_ok=True)
    municipios = gpd.read_file(base.no_projeto(cfg["publicos"]["limite_area"]["arquivo"])).to_crs(4326)
    acre = municipios.geometry.union_all()
    registro = {"baixados": [], "inexistentes": []}
    conta = {"pixels_regiao": 0, "pixels_faltando": 0, "pixels_preenchidos": 0, "km2_preenchidos": 0.0, "pixels_sem_dem": 0, "comparados": 0, "soma_dif": 0.0, "soma_abs": 0.0, "costura": 0, "soma_dif_costura": 0.0, "soma_abs_costura": 0.0}
    hist = np.zeros(BORDAS.size - 1, dtype=np.int64)
    hist_costura = np.zeros(BORDAS.size - 1, dtype=np.int64)
    inicio = time.perf_counter()
    with rasterio.open(origem) as src:
        H, W, T, crs = src.height, src.width, src.transform, src.crs
        perfil = {"driver": "GTiff", "width": W, "height": H, "count": 1, "dtype": src.dtypes[0], "crs": crs, "transform": T, "nodata": src.nodata, "compress": "deflate", "predictor": 2, "tiled": True, "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
        parcial = destino.with_name(destino.stem + ".parcial.tif")
        with rasterio.open(parcial, "w", **perfil) as dst:
            for r0 in range(0, H, BLOCO):
                h = min(BLOCO, H - r0)
                a0, a1 = max(0, r0 - COSTURA), min(H, r0 + h + COSTURA)
                dentro = features.rasterize([(acre, 1)], out_shape=(a1 - a0, W), transform=transform_janela(Window(0, a0, W, a1 - a0), T), fill=0, all_touched=False, dtype="uint8") > 0
                regiao = ndimage.binary_dilation(dentro, iterations=DILATACAO)
                del dentro
                alt = src.read(1, window=Window(0, a0, W, a1 - a0))
                # A condição abaixo trata altitude menor ou igual a zero como lacuna neste
                # insumo, na região de interesse. As linhas extras ao redor de cada faixa
                # permitem comparar as fontes perto das bordas.
                falta = (alt <= 0) & regiao
                centro = slice(r0 - a0, r0 - a0 + h)
                conta["pixels_regiao"] += int(regiao[centro].sum())
                conta["pixels_faltando"] += int(falta[centro].sum())
                if falta.any():
                    lin, col = np.nonzero(falta)
                    lon = T.c + (col + 0.5) * T.a
                    lat = T.f + (a0 + lin + 0.5) * T.e
                    for la, lo in sorted(tiles_necessarios(lon, lat)):
                        baixar_tile(pasta_dem, la, lo, registro)
                    c0, c1 = max(0, int(col.min()) - COSTURA), min(W, int(col.max()) + 1 + COSTURA)
                    del lin, col, lon, lat
                    janela = Window(c0, a0, c1 - c0, a1 - a0)
                    dem = dem_janela(sorted(pasta_dem.glob("Copernicus_DSM_COG_10_*_DEM.tif")), janela, T, crs)
                    sub = alt[:, c0:c1]
                    ok = falta[:, c0:c1] & np.isfinite(dem)
                    preencher = ok[centro]
                    conta["pixels_preenchidos"] += int(preencher.sum())
                    conta["pixels_sem_dem"] += int((falta[centro, c0:c1] & ~np.isfinite(dem[centro])).sum())
                    lat_linhas = T.f + (r0 + np.arange(h) + 0.5) * T.e
                    km2_linha = abs(T.a) * 111.32 * np.cos(np.deg2rad(lat_linhas)) * abs(T.e) * 110.574
                    conta["km2_preenchidos"] += float(preencher.sum(axis=1) @ km2_linha)
                    perto = ndimage.binary_dilation(falta[:, c0:c1], iterations=COSTURA)
                    ambos = regiao[:, c0:c1] & (sub > 0) & np.isfinite(dem)
                    for chave, sel in (("", ambos[centro]), ("_costura", (ambos & perto)[centro])):
                        dif = sub[centro][sel].astype(np.float64) - dem[centro][sel].astype(np.float64)
                        conta["comparados" if not chave else "costura"] += int(dif.size)
                        conta[f"soma_dif{chave}"] += float(dif.sum())
                        conta[f"soma_abs{chave}"] += float(np.abs(dif).sum())
                        (hist if not chave else hist_costura)[:] += np.histogram(np.clip(dif, BORDAS[0], BORDAS[-1] - 1e-6), bins=BORDAS)[0]
                    # Copia do Copernicus apenas onde o dado original falta e há uma altitude
                    # válida já alinhada à grade. A faixa central será escrita nas linhas
                    # correspondentes do novo GeoTIFF.
                    sub[ok] = np.round(dem[ok]).astype(alt.dtype)
                    del dem, ok, perto, ambos
                dst.write(alt[centro], 1, window=Window(0, r0, W, h))
                print(f"linhas {r0 + h} de {H}: faltando {conta['pixels_faltando']}, preenchidos {conta['pixels_preenchidos']}, {time.perf_counter() - inicio:.0f} s", flush=True)
    parcial.replace(destino)

    def mediana(contagem: np.ndarray) -> float | None:
        if contagem.sum() == 0:
            return None
        k = int(np.searchsorted(np.cumsum(contagem), contagem.sum() / 2.0))
        return round(float(0.5 * (BORDAS[k] + BORDAS[k + 1])), 2)

    resumo = {
        "origem": str(origem), "destino": str(destino), "grade": "a mesma da altitude do professor (estaticos reamostra para a grade comum com bilinear)",
        "fonte": "Copernicus DEM GLO-30 (COGs publicos na AWS, 1 segundo de arco, EGM2008), reamostrado com bilinear e arredondado para metro inteiro",
        "regra": f"preenche so os pixels com altitude <= 0 do professor dentro do limite do IBGE 2024 dilatado em {DILATACAO} pixels",
        "pixels_regiao": conta["pixels_regiao"], "pixels_faltando": conta["pixels_faltando"], "pixels_preenchidos": conta["pixels_preenchidos"], "km2_preenchidos": round(conta["km2_preenchidos"], 1), "pixels_sem_dem": conta["pixels_sem_dem"],
        "comparacao_professor_menos_dem": {"pixels": conta["comparados"], "media_m": round(conta["soma_dif"] / max(conta["comparados"], 1), 3), "mediana_m": mediana(hist), "media_absoluta_m": round(conta["soma_abs"] / max(conta["comparados"], 1), 3)},
        "comparacao_na_costura": {"distancia_pixels": COSTURA, "pixels": conta["costura"], "media_m": round(conta["soma_dif_costura"] / max(conta["costura"], 1), 3), "mediana_m": mediana(hist_costura), "media_absoluta_m": round(conta["soma_abs_costura"] / max(conta["costura"], 1), 3)},
        "tiles_baixados": registro["baixados"], "tiles_inexistentes": registro["inexistentes"], "tiles_locais": sorted(p.name for p in pasta_dem.glob("Copernicus_DSM_COG_10_*_DEM.tif")), "segundos": round(time.perf_counter() - inicio, 1),
    }
    base.salvar_json(relatorio, resumo)
    base.salvar_json(base.saida(cfg) / "altitude_preenchida.json", resumo)
    print({k: v for k, v in resumo.items() if not k.startswith("tiles")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
