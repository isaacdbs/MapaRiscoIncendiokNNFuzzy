from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy import ndimage

from . import avaliacao, mapas, r30_atributos as atr, r30_avaliacao as aval, r30_base as base

COR_CICATRIZ = "#00ff00"
COR_FOGO30 = "#ff00ff"
COR_HALO = "#000000"
ESTILO_ACRE = {"dilatar": 1, "ampliar": 1, "linha": 0.7, "halo": 2.0, "legenda": "Cicatrizes de {ano} do MODIS (500 m, contorno ampliado)"}
ESTILO_RECORTE = {"dilatar": 0, "ampliar": 4, "linha": 1.3, "halo": 3.2, "legenda": "Cicatrizes de {ano} do MODIS (500 m)"}
ESTILO_FOGO30 = {"linha": 0.6, "halo": 1.6, "legenda": "Cicatrizes de {ano} do MapBiomas Fogo (30 m)"}
LINHAS_FAIXA_TIFF = 512
DPI = 200


def faixas(arm: atr.Armazem, linhas: int):
    largura, altura = arm.grade.largura, arm.grade.altura
    for r0 in range(0, altura, int(linhas)):
        r1 = min(r0 + int(linhas), altura)
        a, b = np.searchsorted(arm.posicoes, [r0 * largura, r1 * largura])
        yield r0, r1, int(a), int(b)


def arquivo_tif(cfg: dict, nome: str, ano: int) -> Path:
    return base.grande(cfg, "mapas_geotiff") / f"risco_30m_{nome}_{int(ano)}.tif"


def gravar_geotiff(cfg: dict, arm: atr.Armazem, nome: str, ano: int, etiquetas: dict, mon: base.Monitor) -> Path:
    destino = arquivo_tif(cfg, nome, ano)
    if destino.exists():
        return destino
    g = arm.grade
    nodata = float(cfg["mapas"]["nodata"])
    histograma = aval.Histograma.ler(aval.arquivo_histograma(cfg, nome, ano, "corrigido"))
    p = np.load(aval.arquivo_p(cfg, nome, ano), mmap_mode="r")
    perfil = {"driver": "GTiff", "width": g.largura, "height": g.altura, "count": 2, "dtype": "float32", "crs": g.crs, "transform": Affine(*g.transform[:6]), "nodata": nodata, "compress": "lzw", "predictor": 3, "tiled": True, "blockxsize": 512, "blockysize": 512, "BIGTIFF": "YES"}
    temporario = destino.with_name(destino.stem + ".parcial.tif")
    with rasterio.open(temporario, "w", **perfil) as ds:
        for r0, r1, a, b in faixas(arm, LINHAS_FAIXA_TIFF):
            if b == a:
                continue
            # Traduz a posição compacta de cada previsão para a posição do pixel nesta faixa
            # do GeoTIFF. Os pixels fora da máscara recebem o marcador de ausência de dados.
            local = np.asarray(arm.posicoes[a:b], dtype=np.int64) - r0 * g.largura
            valores = np.asarray(p[a:b], dtype=np.float64)
            # A primeira banda guarda o valor do modelo multiplicado por 100. O Random Forest
            # recebe a calibração temporal quando disponível. A segunda guarda o índice
            # percentil. Um índice 90 indica que o pixel está por volta dos 10% maiores
            # valores daquele mapa.
            for banda, dados in ((1, 100.0 * valores), (2, histograma.indice(valores))):
                faixa = np.full((r1 - r0) * g.largura, nodata, dtype=np.float32)
                faixa[local] = dados
                ds.write(faixa.reshape(r1 - r0, g.largura), banda, window=Window(0, r0, g.largura, r1 - r0))
        ds.set_band_description(1, "probabilidade_pct")
        ds.set_band_description(2, "indice_risco")
        ds.update_tags(**{str(k): str(v) for k, v in etiquetas.items()})
    temporario.replace(destino)
    mon(f"GeoTIFF {destino.name}: {destino.stat().st_size / 2**30:.2f} GB")
    return destino


def reduzir(cfg: dict, arm: atr.Armazem, nome: str, ano: int) -> tuple[np.ndarray, tuple]:
    caminho = aval.pasta_mapas(cfg) / f"reduzido_{nome}_{int(ano)}.npz"
    fator = int(cfg["mapas"]["reducao"])
    g = arm.grade
    a, b, c, d, e, f = g.transform[:6]
    transform = (a * fator, b, c, d, e * fator, f)
    if caminho.exists():
        return np.load(caminho)["media"], transform
    altura, largura = math.ceil(g.altura / fator), math.ceil(g.largura / fator)
    soma = np.zeros(altura * largura, dtype=np.float64)
    contagem = np.zeros(altura * largura, dtype=np.int64)
    p = np.load(aval.arquivo_p(cfg, nome, ano), mmap_mode="r")
    for r0, r1, i0, i1 in faixas(arm, fator * 50):
        if i1 == i0:
            continue
        lin, col = np.divmod(np.asarray(arm.posicoes[i0:i1], dtype=np.int64), g.largura)
        celula = (lin // fator) * largura + col // fator
        soma += np.bincount(celula, weights=np.asarray(p[i0:i1], dtype=np.float64), minlength=soma.size)
        contagem += np.bincount(celula, minlength=contagem.size)
    media = np.where(contagem > 0, soma / np.maximum(contagem, 1), np.nan).reshape(altura, largura).astype(np.float32)
    np.savez(caminho, media=media, contagem=contagem.reshape(altura, largura))
    return media, transform


def _extensao(transform, forma) -> tuple[float, float, float, float]:
    a, _, c, _, e, f = (float(v) for v in transform[:6])
    return c, c + a * forma[1], f + e * forma[0], f


def mascara_cicatriz(arm: atr.Armazem, ano: int) -> np.ndarray | None:
    if int(ano) not in arm.queimou500:
        return None
    return arm.queimou500[int(ano)].reshape(arm.forma500) & (arm.cobertura500().reshape(arm.forma500) > 0)


def _recortar_500(arm: atr.Armazem, mascara: np.ndarray, limites, margem: int = 3) -> tuple[np.ndarray, tuple]:
    a, _, c, _, e, f = (float(v) for v in arm.transform500[:6])
    esquerda, direita, baixo, cima = (float(v) for v in limites)
    altura, largura = mascara.shape
    c0 = min(max(int(np.floor((esquerda - c) / a)) - margem, 0), largura)
    c1 = min(max(int(np.ceil((direita - c) / a)) + margem, c0), largura)
    r0 = min(max(int(np.floor((cima - f) / e)) - margem, 0), altura)
    r1 = min(max(int(np.ceil((baixo - f) / e)) + margem, r0), altura)
    return mascara[r0:r1, c0:c1], (a, 0.0, c + c0 * a, 0.0, e, f + r0 * e)


def _desenhar_cicatriz(ax, arm: atr.Armazem, ano: int, estilo: dict, limites) -> Line2D | None:
    mascara = mascara_cicatriz(arm, ano)
    if mascara is None:
        return None
    efeito = [patheffects.withStroke(linewidth=float(estilo["halo"]), foreground=COR_HALO)]
    alca = Line2D([], [], color=COR_CICATRIZ, linewidth=float(estilo["linha"]) + 0.5, path_effects=efeito, label=str(estilo["legenda"]).format(ano=int(ano)))
    if int(estilo["dilatar"]) > 0:
        mascara = ndimage.binary_dilation(mascara, iterations=int(estilo["dilatar"]))
    sub, transform = _recortar_500(arm, mascara, limites)
    if not sub.any():
        return alca
    fator = int(estilo["ampliar"])
    grade = np.kron(sub, np.ones((fator, fator), dtype=bool)) if fator > 1 else sub
    linhas = ax.contour(grade.astype(np.float32), levels=[0.5], colors=COR_CICATRIZ, linewidths=float(estilo["linha"]), extent=_extensao(transform, sub.shape), origin="upper")
    linhas.set_path_effects(efeito)
    return alca


def _desenhar_fogo30(ax, arm: atr.Armazem, ano: int, limites) -> Line2D | None:
    if not arm.tem_rotulo(ano, "fogo"):
        return None
    g = arm.grade
    a, _, c, _, e, f = (float(v) for v in g.transform[:6])
    esquerda, direita, baixo, cima = (float(v) for v in limites)
    c0 = max(int(np.floor((esquerda - c) / a)) - 1, 0)
    c1 = min(int(np.ceil((direita - c) / a)) + 1, g.largura)
    r0 = max(int(np.floor((cima - f) / e)) - 1, 0)
    r1 = min(int(np.ceil((baixo - f) / e)) + 1, g.altura)
    efeito = [patheffects.withStroke(linewidth=float(ESTILO_FOGO30["halo"]), foreground=COR_HALO)]
    alca = Line2D([], [], color=COR_FOGO30, linewidth=float(ESTILO_FOGO30["linha"]) + 0.5, path_effects=efeito, label=str(ESTILO_FOGO30["legenda"]).format(ano=int(ano)))
    if c1 <= c0 or r1 <= r0:
        return alca
    planas = np.asarray(arm.posicoes[np.asarray(arm.positivos(ano, "fogo"), dtype=np.int64)], dtype=np.int64)
    i0, i1 = (int(v) for v in np.searchsorted(planas, [r0 * g.largura, r1 * g.largura]))
    lin, col = np.divmod(planas[i0:i1], g.largura)
    dentro = (col >= c0) & (col < c1)
    if not dentro.any():
        return alca
    grade = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
    grade[lin[dentro] - r0, col[dentro] - c0] = 1.0
    linhas = ax.contour(grade, levels=[0.5], colors=COR_FOGO30, linewidths=float(ESTILO_FOGO30["linha"]), extent=_extensao((a, 0.0, c + c0 * a, 0.0, e, f + r0 * e), grade.shape), origin="upper")
    linhas.set_path_effects(efeito)
    return alca


def peso_cicatrizes(arm: atr.Armazem, ano: int, fonte: str = "modis") -> np.ndarray | None:
    if fonte == "modis":
        return mascara_cicatriz(arm, ano)
    if fonte != "fogo":
        raise SystemExit(f"ERRO fonte de cicatriz {fonte!r}; validas: modis, fogo")
    if not arm.tem_rotulo(ano, "fogo"):
        return None
    idx = np.asarray(arm.idx500[np.asarray(arm.positivos(ano, "fogo"), dtype=np.int64)], dtype=np.int64)
    return np.bincount(idx, minlength=arm.forma500[0] * arm.forma500[1]).reshape(arm.forma500)


def janela_mais_cicatrizes(arm: atr.Armazem, ano: int, largura_graus: float, altura_graus: float, fonte: str = "modis") -> tuple[float, float, float, float] | None:
    mascara = peso_cicatrizes(arm, ano, fonte)
    if mascara is None or not mascara.any():
        return None
    a, _, c, _, e, f = (float(v) for v in arm.transform500[:6])
    altura, largura = mascara.shape
    nc = min(max(1, int(round(float(largura_graus) / a))), largura)
    nl = min(max(1, int(round(float(altura_graus) / -e))), altura)
    integral = np.zeros((altura + 1, largura + 1), dtype=np.int64)
    integral[1:, 1:] = mascara.astype(np.int64).cumsum(axis=0).cumsum(axis=1)
    soma = integral[nl:, nc:] - integral[:-nl, nc:] - integral[nl:, :-nc] + integral[:-nl, :-nc]
    r0, c0 = (int(v) for v in np.unravel_index(int(np.argmax(soma)), soma.shape))
    lon0, topo = c + c0 * a, f + r0 * e
    return lon0, topo + nl * e, lon0 + nc * a, topo


def tamanho_recorte(cfg: dict) -> tuple[float, float]:
    lon0, lat0, lon1, lat1 = (float(v) for v in cfg["mapas"]["recorte_lonlat"])
    return lon1 - lon0, lat1 - lat0


def _limites(valores: np.ndarray, transform) -> tuple[float, float, float, float]:
    linhas = np.flatnonzero(np.isfinite(valores).any(axis=1))
    colunas = np.flatnonzero(np.isfinite(valores).any(axis=0))
    a, _, c, _, e, f = (float(v) for v in transform[:6])
    return c + a * colunas[0], c + a * (colunas[-1] + 1), f + e * (linhas[-1] + 1), f + e * linhas[0]


def _figura(arm: atr.Armazem, valores: np.ndarray, transform, cortes, rotulos_barra, titulo_barra: str, titulo: str, ano: int, destino: Path, contorno: bool = False, limites=None, fogo30: bool = False) -> Path:
    cortes = [float(v) for v in cortes]
    cmap = ListedColormap(mapas.cores_classes(len(cortes) - 1)).with_extremes(bad=(1.0, 1.0, 1.0, 0.0))
    norma = BoundaryNorm(cortes, cmap.N)
    fig, ax = plt.subplots(figsize=(12, 7.2))
    imagem = ax.imshow(np.ma.masked_invalid(valores), cmap=cmap, norm=norma, extent=_extensao(transform, valores.shape), origin="upper", interpolation="nearest")
    esquerda, direita, baixo, cima = limites if limites is not None else _limites(valores, transform)
    alcas = []
    if fogo30:
        alcas.append(_desenhar_fogo30(ax, arm, ano, (esquerda, direita, baixo, cima)))
    alcas.append(_desenhar_cicatriz(ax, arm, ano, ESTILO_RECORTE if contorno else ESTILO_ACRE, (esquerda, direita, baixo, cima)))
    alcas = [a for a in alcas if a is not None]
    ax.set_xlim(esquerda, direita)
    ax.set_ylim(baixo, cima)
    ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (baixo + cima))))
    barra = fig.colorbar(imagem, ax=ax, ticks=cortes, fraction=0.035, pad=0.02)
    if rotulos_barra is not None:
        barra.set_ticklabels(rotulos_barra)
    barra.set_label(titulo_barra)
    if alcas:
        ax.legend(handles=alcas, loc="lower left", fontsize=8)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title(titulo)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return destino


def _indice_celulas(media: np.ndarray) -> np.ndarray:
    indice = np.full(media.shape, np.nan, dtype=np.float32)
    valido = np.isfinite(media)
    indice[valido] = avaliacao.indice_percentil(media[valido].astype(np.float64))
    return indice


def png_ano(cfg: dict, arm: atr.Armazem, nome: str, ano: int, titulo_modelo: str, destino: Path | None = None) -> Path:
    destino = Path(destino) if destino is not None else base.saida(cfg, "mapas") / f"risco_30m_{nome}_{int(ano)}.png"
    if destino.exists():
        return destino
    media, transform = reduzir(cfg, arm, nome, ano)
    fator = int(cfg["mapas"]["reducao"])
    titulo = f"Risco de incêndio {ano} | {titulo_modelo}\nprevisão em 30 m, mostrada como média em blocos de {30 * fator} m"
    return _figura(arm, _indice_celulas(media), transform, cfg["mapas"]["cortes_percentil"], None, mapas.ROTULO_INDICE, titulo, ano, destino)


def _formatar_pct(valor: float) -> str:
    pct = 100.0 * valor
    casas = 3 if pct < 0.1 else 2 if pct < 10 else 1
    return f"{pct:.{casas}f}%".replace(".", ",")


def escala_fixa(cfg: dict, arm: atr.Armazem, nome: str, anos, titulo_modelo: str) -> list[Path]:
    medias = {int(a): reduzir(cfg, arm, nome, a) for a in anos}
    juntos = np.concatenate([m[np.isfinite(m)].astype(np.float64) for m, _ in medias.values()])
    percentis = [float(v) for v in cfg["mapas"]["cortes_percentil"]]
    cortes = np.quantile(juntos, [v / 100.0 for v in percentis])
    for i in range(1, cortes.size):
        if cortes[i] <= cortes[i - 1]:
            cortes[i] = np.nextafter(cortes[i - 1], np.inf)
    tabela = pd.DataFrame({"percentil_conjunto": percentis, "probabilidade": cortes, "probabilidade_pct": 100 * cortes, "anos": "+".join(str(a) for a in medias), "modelo": nome})
    tabela.to_csv(base.saida(cfg, "tabelas") / f"escala_fixa_{nome}.csv", index=False)
    rotulos = [_formatar_pct(v) for v in cortes]
    fator = int(cfg["mapas"]["reducao"])
    saidas = []
    for ano, (media, transform) in medias.items():
        destino = base.saida(cfg, "mapas") / f"risco_30m_{nome}_{ano}_escala_fixa.png"
        if not destino.exists():
            titulo = f"Probabilidade de queima {ano} | {titulo_modelo}\nescala comum a {' e '.join(str(a) for a in medias)}, média em blocos de {30 * fator} m"
            _figura(arm, media, transform, cortes, rotulos, "Probabilidade prevista (cortes nos percentis do conjunto dos anos)", titulo, ano, destino)
        saidas.append(destino)
    return saidas


def janela_indice(cfg: dict, arm: atr.Armazem, nome: str, ano: int, limites) -> tuple[np.ndarray, tuple] | None:
    lon0, lat0, lon1, lat1 = (float(v) for v in limites)
    g = arm.grade
    a, _, c, _, e, f = (float(v) for v in g.transform[:6])
    c0, c1 = max(int(np.floor((lon0 - c) / a)), 0), min(int(np.ceil((lon1 - c) / a)), g.largura)
    r0, r1 = max(int(np.floor((lat1 - f) / e)), 0), min(int(np.ceil((lat0 - f) / e)), g.altura)
    if c1 <= c0 or r1 <= r0:
        return None
    histograma = aval.Histograma.ler(aval.arquivo_histograma(cfg, nome, ano, "corrigido"))
    p = np.load(aval.arquivo_p(cfg, nome, ano), mmap_mode="r")
    i0, i1 = (int(v) for v in np.searchsorted(arm.posicoes, [r0 * g.largura, r1 * g.largura]))
    lin, col = np.divmod(np.asarray(arm.posicoes[i0:i1], dtype=np.int64), g.largura)
    dentro = (col >= c0) & (col < c1)
    janela = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
    janela[lin[dentro] - r0, col[dentro] - c0] = histograma.indice(np.asarray(p[i0:i1], dtype=np.float64)[dentro])
    return janela, (a, 0.0, c + c0 * a, 0.0, e, f + r0 * e)


def png_recorte(cfg: dict, arm: atr.Armazem, nome: str, ano: int, titulo_modelo: str, limites=None, destino: Path | None = None, descricao: str | None = None, fogo30: bool = False) -> Path | None:
    destino = Path(destino) if destino is not None else base.saida(cfg, "mapas") / f"risco_30m_{nome}_{int(ano)}_recorte.png"
    if destino.exists():
        return destino
    lon0, lat0, lon1, lat1 = (float(v) for v in (limites if limites is not None else cfg["mapas"]["recorte_lonlat"]))
    resultado = janela_indice(cfg, arm, nome, ano, (lon0, lat0, lon1, lat1))
    if resultado is None or not np.isfinite(resultado[0]).any():
        return None
    indice, transform = resultado
    area = f"{descricao}, " if descricao else ""
    titulo = f"Risco de incêndio {ano} | {titulo_modelo}\n30 m sem redução, {area}lon {lon0:.2f} a {lon1:.2f}, lat {lat0:.2f} a {lat1:.2f}"
    return _figura(arm, indice, transform, cfg["mapas"]["cortes_percentil"], None, mapas.ROTULO_INDICE, titulo, ano, destino, contorno=True, limites=(lon0, lon1, lat0, lat1), fogo30=fogo30)


def gerar(cfg: dict, arm: atr.Armazem, nomes: dict[str, str], anos, etiquetas: dict[str, dict], mon: base.Monitor, geotiff=None) -> pd.DataFrame:
    linhas = []
    for nome, titulo in nomes.items():
        for ano in anos:
            if not aval.arquivo_p(cfg, nome, ano).exists():
                mon(f"AVISO sem predicao de {nome} {ano}; mapas pulados")
                continue
            if geotiff is None or nome in geotiff:
                tif = gravar_geotiff(cfg, arm, nome, ano, {**etiquetas.get(nome, {}), "ano": ano, "bandas": "1=probabilidade_pct (%), 2=indice_risco (percentil no ano, 0-100)"}, mon)
                linhas.append({"modelo": nome, "ano": int(ano), "tipo": "geotiff", "caminho": str(tif), "unidade": "banda 1: %; banda 2: percentil"})
            linhas.append({"modelo": nome, "ano": int(ano), "tipo": "png_acre", "caminho": str(png_ano(cfg, arm, nome, ano, titulo)), "unidade": "percentil"})
            recorte = png_recorte(cfg, arm, nome, ano, titulo)
            if recorte is not None:
                linhas.append({"modelo": nome, "ano": int(ano), "tipo": "png_recorte", "caminho": str(recorte), "unidade": "percentil"})
            janela = janela_mais_cicatrizes(arm, ano, *tamanho_recorte(cfg))
            if janela is not None:
                fogo = png_recorte(cfg, arm, nome, ano, titulo, limites=janela, destino=base.saida(cfg, "mapas") / f"risco_30m_{nome}_{int(ano)}_recorte_cicatrizes.png", descricao=f"área com mais cicatrizes de {int(ano)}")
                if fogo is not None:
                    linhas.append({"modelo": nome, "ano": int(ano), "tipo": "png_recorte_cicatrizes", "caminho": str(fogo), "unidade": "percentil"})
            mon(f"mapas de {nome} {ano}")
        presentes = [a for a in anos if aval.arquivo_p(cfg, nome, a).exists()]
        if len(presentes) > 1:
            for caminho, ano in zip(escala_fixa(cfg, arm, nome, presentes, titulo), presentes):
                linhas.append({"modelo": nome, "ano": int(ano), "tipo": "png_escala_fixa", "caminho": str(caminho), "unidade": "probabilidade"})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(base.saida(cfg, "tabelas") / "indice_mapas_30m.csv", index=False)
    return tabela
