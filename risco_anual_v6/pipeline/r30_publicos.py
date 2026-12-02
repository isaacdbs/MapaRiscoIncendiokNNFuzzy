from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.spatial import cKDTree

from . import r30_base as base

AMBIENTE_GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "8",
    "GDAL_HTTP_RETRY_DELAY": "5",
    "GDAL_HTTP_TIMEOUT": "180",
    "VSI_CACHE": "FALSE",
}
LINHAS_FAIXA = 512
LINHAS_LEITURA = 1024
PONTOS_POR_CONSULTA = 8_000_000
NIVEL1 = {
    3: 1, 4: 1, 5: 1, 6: 1, 49: 1,
    11: 2, 12: 2, 13: 2, 29: 2, 32: 2, 50: 2,
    9: 3, 14: 3, 15: 3, 18: 3, 19: 3, 20: 3, 21: 3, 35: 3, 36: 3, 39: 3, 40: 3, 41: 3, 46: 3, 47: 3, 48: 3, 62: 3,
    22: 4, 23: 4, 24: 4, 25: 4, 30: 4, 75: 4,
    26: 5, 31: 5, 33: 5,
    27: 0,
}
NOMES = {
    3: "Formacao Florestal", 4: "Formacao Savanica", 5: "Mangue", 6: "Floresta Alagavel", 49: "Restinga Arborea",
    11: "Campo Alagado e Area Pantanosa", 12: "Formacao Campestre", 13: "Outras Formacoes nao Florestais", 29: "Afloramento Rochoso", 32: "Apicum", 50: "Restinga Herbacea",
    9: "Silvicultura", 15: "Pastagem", 19: "Lavoura Temporaria", 20: "Cana", 21: "Mosaico de Usos", 35: "Dende", 36: "Lavoura Perene", 39: "Soja", 40: "Arroz",
    41: "Outras Lavouras Temporarias", 46: "Cafe", 47: "Citrus", 48: "Outras Lavouras Perenes", 62: "Algodao",
    22: "Area nao Vegetada", 23: "Praia, Duna e Areal", 24: "Area Urbanizada", 25: "Outras Areas nao Vegetadas", 30: "Mineracao", 75: "Usina Fotovoltaica",
    26: "Corpo D'agua", 31: "Aquicultura", 33: "Rio, Lago e Oceano", 27: "Nao Observado",
}


def configurar_gdal() -> None:
    for chave, valor in AMBIENTE_GDAL.items():
        os.environ.setdefault(chave, valor)


def pasta(cfg: dict, *partes: str) -> Path:
    caminho = Path(cfg["publicos"]["pasta"]).joinpath(*partes)
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def grade_referencia(cfg: dict) -> dict:
    with rasterio.open(base.no_projeto(cfg["publicos"]["grade_referencia"])) as r:
        return {"largura": int(r.width), "altura": int(r.height), "transform": r.transform, "crs": r.crs}


def deslocamento(origem, destino) -> tuple[int, int]:
    if abs(origem.a - destino.a) > 1e-12 or abs(origem.e - destino.e) > 1e-12:
        raise SystemExit("ERRO grade publica com pixel diferente da grade do professor")
    col = (destino.c - origem.c) / origem.a
    lin = (destino.f - origem.f) / origem.e
    if abs(col - round(col)) > 1e-4 or abs(lin - round(lin)) > 1e-4:
        raise SystemExit(f"ERRO grade publica desalinhada da grade do professor: coluna {col}, linha {lin}")
    return int(round(col)), int(round(lin))


def perfil_local(ref: dict, tipo: str, nodata=None) -> dict:
    return {"driver": "GTiff", "width": ref["largura"], "height": ref["altura"], "count": 1, "dtype": tipo, "crs": ref["crs"], "transform": ref["transform"], "nodata": nodata, "compress": "deflate", "predictor": 2 if np.dtype(tipo).kind in "iu" else 3, "tiled": True, "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}


def arquivo_bruto(cfg: dict, tipo: str, ano: int) -> Path:
    return pasta(cfg, f"{tipo}_bruto") / f"{tipo}_{int(ano)}_acre.tif"


def arquivo_mapbiomas(cfg: dict, ano: int) -> Path:
    return base.professor(cfg, "mapbiomas", ano)


def arquivo_agua(cfg: dict, ano: int) -> Path:
    return base.professor(cfg, "agua", ano)


def baixar_recorte(url: str, destino: Path, ref: dict, mon: base.Monitor, threads: int = 8) -> dict:
    # O recorte local pode ser reutilizado quando existem o GeoTIFF e seu registro JSON. Na
    # primeira leitura, o código busca apenas as faixas que intersectam a janela de
    # referência.
    registro = destino.with_suffix(".json")
    if destino.exists() and registro.exists():
        return base.ler_json(registro)
    configurar_gdal()
    inicio = time.perf_counter()
    with rasterio.open(url) as r:
        c0, l0 = deslocamento(r.transform, ref["transform"])
        tipo = r.dtypes[0]
        origem = {"largura": int(r.width), "altura": int(r.height), "nodata": r.nodata}
    if c0 < 0 or l0 < 0 or c0 + ref["largura"] > origem["largura"] or l0 + ref["altura"] > origem["altura"]:
        raise SystemExit(f"ERRO {url}: o recorte do Acre sai da imagem publica")
    local = threading.local()

    def ler(r0: int) -> tuple[int, np.ndarray]:
        altura = min(LINHAS_FAIXA, ref["altura"] - r0)
        janela = Window(c0, l0 + r0, ref["largura"], altura)
        for tentativa in range(6):
            try:
                if not hasattr(local, "ds"):
                    local.ds = rasterio.open(url)
                return r0, local.ds.read(1, window=janela)
            except rasterio.errors.RasterioError as erro:
                if tentativa == 5:
                    raise SystemExit(f"ERRO download {url} linhas {r0}: {erro}")
                if hasattr(local, "ds"):
                    local.ds.close()
                    del local.ds
                time.sleep(15 * (tentativa + 1))

    temporario = destino.with_name(destino.stem + ".parcial.tif")
    contagem = np.zeros(256, dtype=np.int64)
    with rasterio.open(temporario, "w", **perfil_local(ref, tipo)) as ds:
        with ThreadPoolExecutor(max_workers=int(threads)) as executor:
            for r0, dados in executor.map(ler, range(0, ref["altura"], LINHAS_FAIXA)):
                ds.write(dados, 1, window=Window(0, r0, ref["largura"], dados.shape[0]))
                contagem += np.bincount(dados.ravel(), minlength=256)[:256]
                if (r0 // LINHAS_FAIXA) % 8 == 0:
                    mon(f"{destino.name}: linhas {r0 + dados.shape[0]} de {ref['altura']}")
    temporario.replace(destino)
    info = {"url": url, "coluna_inicial": c0, "linha_inicial": l0, "origem": origem, "tipo": tipo, "segundos": round(time.perf_counter() - inicio, 1), "megabytes": round(destino.stat().st_size / 2**20, 1), "valores": {str(v): int(contagem[v]) for v in np.flatnonzero(contagem)}}
    base.salvar_json(registro, info)
    mon(f"{destino.name}: {info['megabytes']} MB em {info['segundos']:.0f} s")
    return info


def baixar(cfg: dict, mon: base.Monitor) -> pd.DataFrame:
    pc = cfg["publicos"]
    ref = grade_referencia(cfg)
    linhas = []
    for tipo in ("cobertura", "fogo"):
        for ano in pc[f"anos_{tipo}"]:
            url = pc[f"url_{tipo}"].format(ano=int(ano))
            info = baixar_recorte(url, arquivo_bruto(cfg, tipo, ano), ref, mon, int(pc.get("threads", 8)))
            valores = {int(k): v for k, v in info["valores"].items()}
            linhas.append({"tipo": tipo, "ano": int(ano), "url": url, "megabytes": info["megabytes"], "segundos": info["segundos"], "pixels_com_valor": int(sum(v for k, v in valores.items() if k > 0))})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(base.saida(cfg, "tabelas") / "downloads_publicos.csv", index=False)
    return tabela


def _faixas(altura: int, passo: int = LINHAS_LEITURA):
    for r0 in range(0, altura, passo):
        yield r0, min(passo, altura - r0)


def mascara_professor(cfg: dict, mon: base.Monitor) -> np.ndarray:
    caminho = pasta(cfg, "derivados") / "mascara_professor.npy"
    if caminho.exists():
        return np.load(caminho)
    mascara = None
    for ano in cfg["publicos"]["anos_professor"]:
        with rasterio.open(base.professor(cfg, "mapbiomas_professor", ano)) as r:
            valido = r.read(1) > 0
        mascara = valido if mascara is None else (mascara & valido)
        mon(f"mascara do professor com {ano}")
    np.save(caminho, mascara)
    return mascara


def area_km2(mascara: np.ndarray, transform) -> float:
    lat = transform.f + (np.arange(mascara.shape[0]) + 0.5) * transform.e
    por_linha = abs(transform.a) * 111.32 * np.cos(np.deg2rad(lat)) * abs(transform.e) * 110.574
    return float(mascara.sum(axis=1) @ por_linha)


def mascara_limite(cfg: dict, regra: dict, antiga: np.ndarray, mon: base.Monitor) -> np.ndarray:
    opcoes = cfg["publicos"]["limite_area"]
    caminho = Path(opcoes["mascara"])
    if caminho.exists():
        return np.load(caminho)
    import geopandas as gpd
    from rasterio import features

    ref = grade_referencia(cfg)
    municipios = gpd.read_file(base.no_projeto(opcoes["arquivo"])).to_crs(ref["crs"])
    geometria = municipios.geometry.union_all() if hasattr(municipios.geometry, "union_all") else municipios.geometry.unary_union
    dentro = features.rasterize([(geometria, 1)], out_shape=(ref["altura"], ref["largura"]), transform=ref["transform"], fill=0, all_touched=False, dtype="uint8") > 0
    mon(f"limite rasterizado: {len(municipios)} municipios, {int(dentro.sum())} pixels")
    ano = int(opcoes.get("ano_classe", cfg["publicos"]["ano_regra"]))
    with rasterio.open(arquivo_bruto(cfg, "cobertura", ano)) as r:
        mascara = tabela_regra(regra)[r.read(1)] > 0
    t = ref["transform"]
    resumo = {"limite": str(opcoes["arquivo"]), "municipios": int(len(municipios)), "all_touched": False, "ano_classe": ano, "pixels_no_limite": int(dentro.sum()), "km2_no_limite": area_km2(dentro, t), "pixels_no_limite_sem_classe": int((dentro & ~mascara).sum())}
    # O centro do pixel precisa cair dentro do limite do Acre e ter uma classe de cobertura
    # válida no ano de referência. O preparo ainda cruza os anos para obter a lista de pixels
    # com dados em toda a série usada.
    mascara &= dentro
    del dentro
    resumo.update({"pixels": int(mascara.sum()), "km2": area_km2(mascara, t), "pixels_mascara_professor": int(antiga.sum()), "km2_mascara_professor": area_km2(antiga, t), "pixels_acrescentados": int((mascara & ~antiga).sum()), "km2_acrescentados": area_km2(mascara & ~antiga, t), "pixels_retirados": int((antiga & ~mascara).sum()), "km2_retirados": area_km2(antiga & ~mascara, t)})
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario = caminho.with_name(caminho.stem + ".parcial.npy")
    np.save(temporario, mascara)
    temporario.replace(caminho)
    base.salvar_json(caminho.with_suffix(".json"), resumo)
    base.salvar_json(base.saida(cfg) / "mascara_limite.json", resumo)
    mon(f"mascara do limite: {resumo}")
    return mascara


def contingencia(caminho_bruto: Path, caminho_professor: Path, mascara: np.ndarray | None = None) -> np.ndarray:
    tabela = np.zeros((256, 6), dtype=np.int64)
    with rasterio.open(caminho_bruto) as rb, rasterio.open(caminho_professor) as rp:
        for r0, altura in _faixas(rb.height):
            janela = Window(0, r0, rb.width, altura)
            bruto = rb.read(1, window=janela).astype(np.int64)
            prof = rp.read(1, window=janela).astype(np.int64)
            ok = (prof > 0) & (prof <= 5)
            if mascara is not None:
                ok &= mascara[r0:r0 + altura]
            tabela += np.bincount(bruto[ok] * 6 + prof[ok], minlength=256 * 6).reshape(256, 6)
    return tabela


def inferir_regra(cfg: dict, mascara: np.ndarray, mon: base.Monitor) -> dict:
    pc = cfg["publicos"]
    ano = int(pc["ano_regra"])
    tabela = contingencia(arquivo_bruto(cfg, "cobertura", ano), base.professor(cfg, "mapbiomas_professor", ano), mascara)
    total = int(tabela.sum())
    linhas, regra = [], dict(NIVEL1)
    for classe in np.flatnonzero(tabela.sum(axis=1)):
        contagens = tabela[classe, 1:]
        destino = int(np.argmax(contagens)) + 1
        regra[int(classe)] = destino
        linhas.append({"classe_colecao": int(classe), "nome": NOMES.get(int(classe), f"classe {int(classe)}"), "pixels": int(contagens.sum()), "fracao_da_area": float(contagens.sum() / total), "classe_professor": destino, "nivel1_mapbiomas": NIVEL1.get(int(classe)), "concordancia": float(contagens[destino - 1] / contagens.sum()), **{f"para_{k}": int(contagens[k - 1]) for k in range(1, 6)}})
    saida = pd.DataFrame(linhas).sort_values("pixels", ascending=False)
    saida.to_csv(base.saida(cfg, "tabelas") / f"regra_mapbiomas_{ano}.csv", index=False)
    observadas = [int(c) for c in np.flatnonzero(tabela.sum(axis=1))]
    concordancia = float(sum(tabela[c, regra[c]] for c in observadas if regra[c] > 0) / total)
    diferentes = {str(c): {"professor": regra[c], "nivel1": NIVEL1.get(c)} for c in observadas if NIVEL1.get(c) != regra[c]}
    resultado = {"ano": ano, "colecao": pc.get("colecao_cobertura"), "regra": {str(k): int(v) for k, v in sorted(regra.items())}, "concordancia": concordancia, "pixels": total, "classes_observadas": observadas, "diferencas_do_nivel1": diferentes}
    base.salvar_json(base.saida(cfg) / "regra_mapbiomas.json", resultado)
    mon(f"regra do MapBiomas {ano}: concordancia {concordancia:.5f}; diferencas do nivel 1: {diferentes}")
    return resultado


def tabela_regra(regra: dict) -> np.ndarray:
    tabela = np.zeros(256, dtype=np.uint8)
    for k, v in regra.items():
        tabela[int(k)] = int(v)
    return tabela


def concordancia_por_ano(cfg: dict, regra: dict, mascara: np.ndarray, mon: base.Monitor) -> pd.DataFrame:
    lookup = tabela_regra(regra)
    linhas = []
    for ano in cfg["publicos"]["anos_professor"]:
        bruto = arquivo_bruto(cfg, "cobertura", ano)
        if not bruto.exists():
            continue
        cont = contingencia(bruto, base.professor(cfg, "mapbiomas_professor", ano), mascara)
        matriz = np.zeros((6, 6), dtype=np.int64)
        for c in np.flatnonzero(cont.sum(axis=1)):
            matriz[lookup[c]] += cont[c]
        total = max(int(matriz.sum()), 1)
        linha = {"ano": int(ano), "pixels": int(matriz.sum()), "concordancia": float(np.trace(matriz[1:, 1:]) / total)}
        for k in range(1, 6):
            linha[f"fracao_professor_{k}"] = float(matriz[:, k].sum() / total)
            linha[f"fracao_publico_{k}"] = float(matriz[k].sum() / total)
        linhas.append(linha)
        mon(f"concordancia {ano}: {linha['concordancia']:.5f}")
    saida = pd.DataFrame(linhas)
    saida.to_csv(base.saida(cfg, "tabelas") / "concordancia_mapbiomas.csv", index=False)
    return saida


def distancia_agua(classes: np.ndarray, posicoes: np.ndarray, largura: int, classe_agua: int = 5) -> np.ndarray:
    plano = np.asarray(classes).ravel()
    agua = posicoes[plano[posicoes] == int(classe_agua)]
    if agua.size == 0:
        raise SystemExit("ERRO distancia ate a agua: nenhum pixel de agua")
    arvore = cKDTree(np.column_stack(np.divmod(agua.astype(np.int64), int(largura))).astype(np.float64))
    saida = np.empty(posicoes.size, dtype=np.float32)
    for ini in range(0, posicoes.size, PONTOS_POR_CONSULTA):
        bloco = posicoes[ini:ini + PONTOS_POR_CONSULTA].astype(np.int64)
        pontos = np.column_stack(np.divmod(bloco, int(largura))).astype(np.float64)
        saida[ini:ini + bloco.size] = arvore.query(pontos, k=1, workers=-1)[0]
    return saida


def conferir_agua(cfg: dict, posicoes: np.ndarray, mon: base.Monitor) -> dict:
    ano = int(cfg["publicos"]["ano_regra"])
    with rasterio.open(base.professor(cfg, "mapbiomas_professor", ano)) as r:
        classes = r.read(1)
        largura = r.width
    calculada = distancia_agua(classes, posicoes, largura)
    del classes
    with rasterio.open(base.professor(cfg, "agua_professor", ano)) as r:
        dele = r.read(1).ravel()[posicoes].astype(np.float64)
    diferenca = np.abs(calculada.astype(np.float64) - dele)
    resultado = {"ano": ano, "pixels": int(posicoes.size), "diferenca_media": float(diferenca.mean()), "diferenca_p99": float(np.quantile(diferenca, 0.99)), "diferenca_maxima": float(diferenca.max()), "fracao_ate_0_01": float((diferenca <= 0.01).mean()), "fracao_ate_1": float((diferenca <= 1.0).mean()), "correlacao": float(np.corrcoef(calculada, dele)[0, 1]), "maximo_professor": float(dele.max()), "maximo_calculado": float(calculada.max()), "mediana_professor": float(np.median(dele)), "unidade": "pixels de 30 m (distancia euclidiana ate o pixel de agua mais proximo)"}
    base.salvar_json(base.saida(cfg) / "conferencia_distancia_agua.json", resultado)
    mon(f"distancia ate a agua {ano}: diferenca media {resultado['diferenca_media']:.4f} px, maxima {resultado['diferenca_maxima']:.3f} px, {100 * resultado['fracao_ate_0_01']:.2f}% iguais")
    return resultado


def derivar(cfg: dict, regra: dict, mascara: np.ndarray, posicoes: np.ndarray, mon: base.Monitor) -> pd.DataFrame:
    ref = grade_referencia(cfg)
    lookup = tabela_regra(regra)
    linhas = []
    for ano in cfg["publicos"]["anos_cobertura"]:
        destino_mb, destino_agua = arquivo_mapbiomas(cfg, ano), arquivo_agua(cfg, ano)
        destino_mb.parent.mkdir(parents=True, exist_ok=True)
        if destino_mb.exists() and destino_agua.exists():
            continue
        with rasterio.open(arquivo_bruto(cfg, "cobertura", ano)) as r:
            bruto = r.read(1)
        simples = lookup[bruto]
        del bruto
        simples[~mascara] = 0
        sem_classe = int((simples.ravel()[posicoes] == 0).sum())
        temporario = destino_mb.with_name(destino_mb.stem + ".parcial.tif")
        with rasterio.open(temporario, "w", **perfil_local(ref, "uint8", 0)) as ds:
            ds.write(simples, 1)
        temporario.replace(destino_mb)
        contagem = np.bincount(simples.ravel()[posicoes], minlength=6)
        distancia = distancia_agua(simples, posicoes, ref["largura"])
        del simples
        cheio = np.zeros(ref["altura"] * ref["largura"], dtype=np.float32)
        cheio[posicoes] = distancia
        temporario = destino_agua.with_name(destino_agua.stem + ".parcial.tif")
        with rasterio.open(temporario, "w", **perfil_local(ref, "float32", 0.0)) as ds:
            ds.write(cheio.reshape(ref["altura"], ref["largura"]), 1)
        temporario.replace(destino_agua)
        del cheio
        linha = {"ano": int(ano), "pixels": int(posicoes.size), "sem_classe": sem_classe, **{f"fracao_classe_{k}": float(contagem[k] / posicoes.size) for k in range(1, 6)}, "distancia_agua_mediana": float(np.median(distancia)), "distancia_agua_maxima": float(distancia.max())}
        linhas.append(linha)
        mon(f"MapBiomas simplificado e distancia ate a agua de {ano}: {linha}")
    tabela = pd.DataFrame(linhas)
    if not tabela.empty:
        caminho = base.saida(cfg, "tabelas") / "derivados_publicos.csv"
        anterior = pd.read_csv(caminho) if caminho.exists() else pd.DataFrame()
        pd.concat([anterior, tabela], ignore_index=True).drop_duplicates("ano", keep="last").sort_values("ano").to_csv(caminho, index=False)
    return tabela


# Primeira etapa da rodada. Os recortes de cobertura e fogo são a entrada. Os mapas anuais
# simplificados e a distância até a água são insumos do preparo.
def executar(cfg: dict) -> dict:
    mon = base.Monitor(cfg, "publicos")
    baixar(cfg, mon)
    mascara = mascara_professor(cfg, mon)
    posicoes = np.flatnonzero(mascara.ravel()).astype(np.int64)
    mon(f"{posicoes.size} pixels na mascara do professor")
    # Na área comum aos dois mapas, compara as classes públicas às classes usadas pelo
    # professor. Para cada classe pública observada, adota a correspondência mais frequente.
    regra = inferir_regra(cfg, mascara, mon)
    concordancia_por_ano(cfg, regra["regra"], mascara, mon)
    agua = conferir_agua(cfg, posicoes, mon)
    if cfg["publicos"].get("limite_area"):
        del posicoes
        mascara = mascara_limite(cfg, regra["regra"], mascara, mon)
        posicoes = np.flatnonzero(mascara.ravel()).astype(np.int64)
        mon(f"{posicoes.size} pixels na mascara do limite")
    derivar(cfg, regra["regra"], mascara, posicoes, mon)
    return {"regra": regra, "agua": agua}
