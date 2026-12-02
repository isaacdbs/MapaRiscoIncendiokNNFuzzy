from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from . import historico, r30_base as base


def _ler(caminho, banda: int = 1) -> np.ndarray:
    with rasterio.open(caminho) as r:
        return r.read(banda)


def _conferir_grade(caminho, grade: base.Grade) -> None:
    with rasterio.open(caminho) as r:
        if (r.width, r.height) != (grade.largura, grade.altura) or not np.allclose(list(r.transform)[:6], grade.transform, rtol=0, atol=1e-9):
            raise SystemExit(f"ERRO {caminho}: grade diferente da do MapBiomas")


def _focal(cfg: dict, cheio: np.ndarray, posicoes: np.ndarray) -> np.ndarray:
    tamanho = 2 * int(cfg["raio_entorno_pixels"]) + 1
    filtrado = ndimage.uniform_filter(cheio, size=tamanho, mode="constant")
    return filtrado.ravel()[posicoes].astype(np.float32)


def grade(cfg: dict, mon: base.Monitor) -> None:
    if base.existe(cfg, "grade.json") and base.existe(cfg, "posicoes"):
        return
    mascara, referencia = None, None
    for ano in cfg["anos_mapbiomas"]:
        with rasterio.open(base.professor(cfg, "mapbiomas", ano)) as r:
            atual = {"largura": r.width, "altura": r.height, "transform": [float(v) for v in list(r.transform)[:6]], "crs": r.crs.to_string()}
            classes = r.read(1)
        if referencia is None:
            referencia = atual
        elif atual["largura"] != referencia["largura"] or atual["altura"] != referencia["altura"] or not np.allclose(atual["transform"], referencia["transform"], rtol=0, atol=1e-9):
            raise SystemExit(f"ERRO MapBiomas {ano}: grade diferente da de {cfg['anos_mapbiomas'][0]}")
        valido = classes > 0
        mascara = valido if mascara is None else (mascara & valido)
        del classes, valido
        mon(f"mascara com MapBiomas {ano}")
    recorte = cfg.get("recorte")
    if recorte:
        l0, l1, c0, c1 = (int(v) for v in recorte)
        janela = np.zeros_like(mascara)
        janela[l0:l1, c0:c1] = True
        mascara &= janela
    # Um raster retangular inclui áreas fora do recorte. posicoes guarda o endereço de cada
    # pixel válido no retângulo, para reconstruir o mapa depois de trabalhar com vetores
    # compactos.
    posicoes = np.flatnonzero(mascara.ravel()).astype(np.int32)
    del mascara
    base.salvar(cfg, "posicoes", posicoes)
    base.salvar_json(base.arquivo_armazem(cfg, "grade.json"), {**referencia, "n_pixels": int(posicoes.size), "recorte": recorte})
    mon(f"{posicoes.size} pixels na mascara")


def mapbiomas(cfg: dict, mon: base.Monitor) -> None:
    g = base.ler_grade(cfg)
    posicoes = base.abrir(cfg, "posicoes", memoria=False)
    forma = (g.altura, g.largura)
    if not base.existe(cfg, "denominador_entorno"):
        cheio = np.zeros(forma[0] * forma[1], dtype=np.float32)
        cheio[posicoes] = 1.0
        base.salvar(cfg, "denominador_entorno", _focal(cfg, cheio.reshape(forma), posicoes))
        del cheio
        mon("denominador do entorno")
    denominador = base.abrir(cfg, "denominador_entorno", memoria=False)
    for ano in cfg["anos_mapbiomas"]:
        if all(base.existe(cfg, f"{p}_{ano}") for p in ("mb", "agro", "agua")):
            continue
        caminho = base.professor(cfg, "mapbiomas", ano)
        _conferir_grade(caminho, g)
        classes = _ler(caminho)
        base.salvar(cfg, f"mb_{ano}", classes.ravel()[posicoes])
        agro = (classes == int(cfg["classe_agropecuaria"])).astype(np.float32)
        del classes
        fracao = _focal(cfg, agro, posicoes) / np.maximum(denominador, 1e-6)
        del agro
        base.salvar(cfg, f"agro_{ano}", np.clip(np.round(100 * fracao), 0, 100).astype(np.uint8))
        del fracao
        caminho = base.professor(cfg, "agua", ano)
        _conferir_grade(caminho, g)
        agua = _ler(caminho)
        base.salvar(cfg, f"agua_{ano}", agua.ravel()[posicoes].astype(np.float32))
        del agua
        mon(f"MapBiomas, agropecuaria e agua de {ano}")


def regra_desmatamento(antes: np.ndarray, depois: np.ndarray, floresta: int, classes) -> np.ndarray:
    return (np.asarray(antes) == int(floresta)) & np.isin(np.asarray(depois), [int(c) for c in classes])


def desmatamento(cfg: dict, mon: base.Monitor) -> None:
    g = base.ler_grade(cfg)
    posicoes = base.abrir(cfg, "posicoes", memoria=False)
    denominador = base.abrir(cfg, "denominador_entorno", memoria=False)
    forma = (g.altura, g.largura)
    for ano in base.anos_com_atributos(cfg):
        if base.existe(cfg, f"desmat_{ano}") and base.existe(cfg, f"fdesm_{ano}"):
            continue
        antes = np.asarray(base.abrir(cfg, f"mb_{ano - 2}"))
        depois = np.asarray(base.abrir(cfg, f"mb_{ano - 1}"))
        desmat = regra_desmatamento(antes, depois, cfg["classe_floresta"], cfg["classes_desmatamento"])
        del antes, depois
        base.salvar(cfg, f"desmat_{ano}", desmat.astype(np.uint8))
        cheio = np.zeros(forma[0] * forma[1], dtype=np.float32)
        cheio[posicoes] = desmat
        del desmat
        fracao = _focal(cfg, cheio.reshape(forma), posicoes) / np.maximum(denominador, 1e-6)
        del cheio
        base.salvar(cfg, f"fdesm_{ano}", np.clip(np.round(100 * fracao), 0, 100).astype(np.uint8))
        mon(f"desmatamento recente de {ano}")


def estaticos(cfg: dict, mon: base.Monitor) -> None:
    g = base.ler_grade(cfg)
    posicoes = base.abrir(cfg, "posicoes", memoria=False)
    if not base.existe(cfg, "estrada"):
        caminho = base.professor(cfg, "estradas")
        _conferir_grade(caminho, g)
        estrada = _ler(caminho)
        base.salvar(cfg, "estrada", estrada.ravel()[posicoes].astype(np.float32))
        del estrada
        mon("distancia ate estrada")
    if not base.existe(cfg, "altitude"):
        with rasterio.open(base.professor(cfg, "altitude")) as r:
            origem = r.read(1).astype(np.float32)
            transform_origem, crs_origem = r.transform, r.crs
        destino = np.full((g.altura, g.largura), np.nan, dtype=np.float32)
        reproject(origem, destino, src_transform=transform_origem, src_crs=crs_origem, dst_transform=rasterio.Affine(*g.transform), dst_crs=g.crs, resampling=Resampling.bilinear, num_threads=8)
        del origem
        base.salvar(cfg, "altitude", destino.ravel()[posicoes])
        del destino
        mon("altitude reamostrada para a grade comum")


def indices_500(lon: np.ndarray, lat: np.ndarray, transform5, largura5: int, altura5: int) -> np.ndarray:
    a, _, c, _, e, f = (float(v) for v in transform5[:6])
    col = np.floor((np.asarray(lon, dtype=np.float64) - c) / a).astype(np.int64)
    lin = np.floor((np.asarray(lat, dtype=np.float64) - f) / e).astype(np.int64)
    if (col < 0).any() or (col >= largura5).any() or (lin < 0).any() or (lin >= altura5).any():
        raise SystemExit("ERRO pixel de 30 m fora da grade de 500 m")
    return (lin * int(largura5) + col).astype(np.int32)


def indices_celulas(x: np.ndarray, y: np.ndarray, transform9, grade900: np.ndarray) -> np.ndarray:
    a, _, c, _, e, f = (float(v) for v in transform9[:6])
    col = np.floor((np.asarray(x, dtype=np.float64) - c) / a).astype(np.int64)
    lin = np.floor((np.asarray(y, dtype=np.float64) - f) / e).astype(np.int64)
    altura, largura = grade900.shape
    dentro = (col >= 0) & (col < largura) & (lin >= 0) & (lin < altura)
    valores = np.full(col.size, -1, dtype=np.int32)
    valores[dentro] = grade900[lin[dentro], col[dentro]]
    return valores


def indices(cfg: dict, mon: base.Monitor) -> None:
    if base.existe(cfg, "idx500") and base.existe(cfg, "idx900"):
        return
    g = base.ler_grade(cfg)
    posicoes = base.abrir(cfg, "posicoes")
    with rasterio.open(base.no_projeto(cfg["cicatriz_500m"])) as r:
        t5, h5, w5 = r.transform, r.height, r.width
    with rasterio.open(base.no_projeto(cfg["grade_900m"])) as r:
        t9, h9, w9, crs9 = r.transform, r.height, r.width, r.crs.to_string()
    tabela = pd.read_parquet(base.no_projeto(cfg["predicoes_900m"]), columns=["celula", "lin", "col", "modelo"])
    tabela = tabela[tabela["modelo"] == tabela["modelo"].iloc[0]]
    grade900 = np.full((h9, w9), -1, dtype=np.int32)
    grade900[tabela["lin"].to_numpy(), tabela["col"].to_numpy()] = tabela["celula"].to_numpy()
    transformador = Transformer.from_crs(g.crs, crs9, always_xy=True)
    idx500 = np.empty(posicoes.size, dtype=np.int32)
    idx900 = np.empty(posicoes.size, dtype=np.int32)
    passo = int(cfg["bloco_pixels"])
    for ini in range(0, posicoes.size, passo):
        fim = min(ini + passo, posicoes.size)
        lon, lat = g.lonlat(posicoes[ini:fim])
        idx500[ini:fim] = indices_500(lon, lat, tuple(t5)[:6], w5, h5)
        x, y = transformador.transform(lon, lat)
        idx900[ini:fim] = indices_celulas(np.asarray(x), np.asarray(y), tuple(t9)[:6], grade900)
        mon(f"indices 500 m e 900 m: {fim} de {posicoes.size}")
    base.salvar(cfg, "idx500", idx500)
    base.salvar(cfg, "idx900", idx900)
    base.salvar_json(base.saida(cfg) / "indices.json", {"pixels": int(posicoes.size), "com_celula_900m": int((idx900 >= 0).sum()), "celulas_900m_cobertas": int(np.unique(idx900[idx900 >= 0]).size), "pixels_500m_cobertos": int(np.unique(idx500).size)})


def _anos_das_bandas(descricoes) -> list[int]:
    anos = []
    for i, texto in enumerate(descricoes):
        achado = re.search(r"(19|20)\d{2}", texto or "")
        if not achado:
            raise SystemExit(f"ERRO cicatriz de 500 m: banda {i + 1} sem ano na descricao ({texto!r})")
        anos.append(int(achado.group(0)))
    return anos


def rotulos(cfg: dict, mon: base.Monitor) -> None:
    with rasterio.open(base.no_projeto(cfg["cicatriz_500m"])) as r:
        pilha = r.read()
        anos = _anos_das_bandas(r.descriptions)
        transform5 = [float(v) for v in list(r.transform)[:6]]
    h5, w5 = pilha.shape[1:]
    queimou = {ano: (pilha[i] > 0).ravel() for i, ano in enumerate(anos)}
    ultimo_dia = int(cfg["pre_temporada"]["ultimo_dia_do_ano"])
    vazamento = []
    for i, ano in enumerate(anos):
        dias = pilha[i][pilha[i] > 0]
        vazamento.append({"ano": ano, "pixels_500m": int(dias.size), "ate_dia_do_ano": ultimo_dia, "fracao_ate_o_dia": float((dias <= ultimo_dia).mean()) if dias.size else float("nan")})
    del pilha
    pd.DataFrame(vazamento).to_csv(base.saida(cfg, "tabelas") / "cicatrizes_pre_temporada.csv", index=False)
    if not base.existe(cfg, "queimou_500m.npz"):
        base.salvar_npz(cfg, "queimou_500m.npz", anos=np.array(anos), pilha=np.stack([queimou[a] for a in anos]), forma=np.array([h5, w5]), transform=np.array(transform5))
    teto, tau = int(cfg["historico"]["teto_anos"]), float(cfg["historico"]["tau_anos"])
    janela = int(cfg["janela_historico_500m"])
    anos_rotulo = sorted(set(cfg["anos_trabalho"]) | {int(cfg["protocolo"]["ano_treino"]), int(cfg["protocolo"]["ano_teste"]), int(cfg["protocolo"]["ano_teste"]) - 1})
    for ano in sorted(set(anos_rotulo) | set(base.anos_previsao(cfg))):
        if base.existe(cfg, f"historico_{ano}.npz"):
            continue
        base.salvar_npz(cfg, f"historico_{ano}.npz", **historico_500m(queimou, ano, (h5, w5), teto, tau, janela))
    mon("rotulos e historico de 500 m")
    _positivos(cfg, mon, queimou, anos, anos_rotulo)


def historico_500m(queimou: dict, ano: int, forma: tuple[int, int], teto: int, tau: float, janela: int) -> dict[str, np.ndarray]:
    anteriores = {s: v for s, v in queimou.items() if int(s) < int(ano)}
    if not anteriores:
        raise SystemExit(f"ERRO historico de 500 m: nenhum ano de cicatriz antes de {ano}")
    atributos = historico.atributos(anteriores, ano, teto, tau)
    entorno = np.zeros(forma[0] * forma[1], dtype=np.float64)
    for s, valores in anteriores.items():
        vizinhos = ndimage.uniform_filter(np.asarray(valores).reshape(forma).astype(np.float32), size=int(janela), mode="constant")
        entorno += np.exp(-(int(ano) - int(s)) / float(tau)) * vizinhos.ravel()
    anterior = np.nan_to_num(atributos["queimou_ano_anterior"], nan=0.0)
    return {"anos_desde": atributos["anos_desde_ultima_queima"].astype(np.float32), "decaido": atributos["historico_decaido"].astype(np.float32), "anterior": anterior.astype(np.float32), "entorno": entorno.astype(np.float32)}


def _positivos(cfg: dict, mon: base.Monitor, queimou: dict, anos: list[int], anos_rotulo: list[int]) -> None:
    faltam = [a for a in anos_rotulo if not base.existe(cfg, f"positivos_corrigido_{a}")]
    if faltam:
        idx500 = base.abrir(cfg, "idx500")
        partes = {a: [] for a in faltam}
        passo = int(cfg["bloco_pixels"])
        for ini in range(0, idx500.size, passo):
            bloco = np.asarray(idx500[ini:ini + passo])
            for a in faltam:
                partes[a].append(np.flatnonzero(queimou[a][bloco]).astype(np.int64) + ini)
            mon(f"positivos corrigidos: {min(ini + passo, idx500.size)} de {idx500.size}")
        for a in faltam:
            base.salvar(cfg, f"positivos_corrigido_{a}", np.concatenate(partes[a]).astype(np.int32))
    posicoes = base.abrir(cfg, "posicoes", memoria=False)
    conferencia = []
    for a in anos_rotulo:
        if not base.existe(cfg, f"positivos_professor_{a}"):
            banda = anos.index(a) + 1
            marcado = _ler(base.professor(cfg, "cicatriz_centroides"), banda).ravel()
            total = int((marcado > 0).sum())
            base.salvar(cfg, f"positivos_professor_{a}", np.flatnonzero(marcado[posicoes] > 0).astype(np.int32))
            del marcado
        else:
            total = -1
        prof = base.abrir(cfg, f"positivos_professor_{a}", memoria=False)
        corr = base.abrir(cfg, f"positivos_corrigido_{a}", memoria=False)
        conferencia.append({"ano": a, "pixels_professor_no_raster": total, "pixels_professor_na_mascara": int(prof.size), "pixels_corrigidos_na_mascara": int(corr.size), "professor_dentro_do_corrigido": float(np.isin(prof, corr).mean()) if prof.size else float("nan"), "pixels_500m_queimados": int(queimou[a].sum())})
        mon(f"conferencia dos rotulos de {a}")
    pd.DataFrame(conferencia).to_csv(base.saida(cfg, "tabelas") / "conferencia_rotulos.csv", index=False)


def _datas(caminho) -> tuple[list[date], int]:
    with rasterio.open(caminho) as r:
        datas = []
        for i, texto in enumerate(r.descriptions):
            achado = re.match(r"(\d{4})(\d{2})(\d{2})", texto or "")
            if not achado:
                raise SystemExit(f"ERRO {caminho}: banda {i + 1} sem data ({texto!r})")
            datas.append(date(int(achado.group(1)), int(achado.group(2)), int(achado.group(3))))
        return datas, r.count


def clima(cfg: dict, mon: base.Monitor) -> None:
    if base.existe(cfg, "clima.npz"):
        return
    anual = pd.read_parquet(base.no_projeto(cfg["clima_anual"]))
    primeiro = anual[anual["ano"] == anual["ano"].min()].sort_values("cli_id")
    lin = primeiro["cli_lin"].to_numpy(dtype=np.int64)
    col = primeiro["cli_col"].to_numpy(dtype=np.int64)
    arquivos = {v: [base.no_projeto(c) for c in lista] for v, lista in cfg["clima_diario"].items()}
    with rasterio.open(arquivos["umidade"][0]) as r:
        transform, forma = [float(v) for v in list(r.transform)[:6]], (r.height, r.width)
    ordem = lin * forma[1] + col
    if not (np.diff(ordem) > 0).all():
        raise SystemExit("ERRO clima: cli_id nao segue a ordem das linhas da mascara")
    valores = {}
    for ano, grupo in anual.groupby("ano"):
        grupo = grupo.sort_values("cli_id")
        valores[f"ur_ano_{int(ano)}"] = grupo["ur_media"].to_numpy(dtype=np.float64)
        valores[f"prec_ano_{int(ano)}"] = grupo["prec_acum"].to_numpy(dtype=np.float64)
    ultimo_mes = int(cfg["pre_temporada"]["ultimo_mes"])
    for nome, chave, agregar in (("precipitacao", "prec_pre", np.sum), ("umidade", "ur_pre", np.mean)):
        por_ano = {ano: [] for ano in cfg["anos_trabalho"]}
        for caminho in arquivos[nome]:
            datas, _ = _datas(caminho)
            with rasterio.open(caminho) as r:
                for ano in cfg["anos_trabalho"]:
                    bandas = [i + 1 for i, d in enumerate(datas) if d.year == ano and d.month <= ultimo_mes]
                    if bandas:
                        por_ano[ano].append(r.read(bandas)[:, lin, col])
        for ano, partes in por_ano.items():
            dias = np.concatenate(partes, axis=0) if partes else np.empty((0, lin.size))
            esperado = (date(ano, ultimo_mes + 1, 1) - date(ano, 1, 1)).days if ultimo_mes < 12 else 365
            if dias.shape[0] != esperado:
                raise SystemExit(f"ERRO clima {nome} {ano}: {dias.shape[0]} dias de janeiro a {ultimo_mes}, esperado {esperado}")
            valores[f"{chave}_{ano}"] = agregar(dias, axis=0)
        mon(f"pre-temporada de {nome}")
    base.salvar_npz(cfg, "clima.npz", transform=np.array(transform), forma=np.array(forma), lin=lin, col=col, **valores)


def fogo30(cfg: dict, mon: base.Monitor) -> None:
    opcoes = cfg.get("fogo30")
    if not opcoes:
        return
    g = base.ler_grade(cfg)
    posicoes = base.abrir(cfg, "posicoes", memoria=False)
    fontes = sorted(int(a) for a in opcoes["anos"])
    contagens = []
    for ano in fontes:
        if not base.existe(cfg, f"positivos_fogo_{ano}"):
            caminho = Path(str(opcoes["arquivo"]).format(ano=ano))
            _conferir_grade(caminho, g)
            marcado = _ler(caminho).ravel()
            base.salvar(cfg, f"positivos_fogo_{ano}", np.flatnonzero(marcado[posicoes] > 0).astype(np.int32))
            del marcado
            mon(f"cicatrizes de 30 m do MapBiomas Fogo {ano}")
        fogo = np.asarray(base.abrir(cfg, f"positivos_fogo_{ano}"), dtype=np.int64)
        linha = {"ano": ano, "pixels_fogo_30m": int(fogo.size), "fracao_da_mascara": float(fogo.size / posicoes.size)}
        if base.existe(cfg, f"positivos_corrigido_{ano}"):
            modis = np.asarray(base.abrir(cfg, f"positivos_corrigido_{ano}"), dtype=np.int64)
            comum = int(np.intersect1d(fogo, modis, assume_unique=True).size)
            linha.update({"pixels_modis_30m": int(modis.size), "pixels_em_comum": comum, "fogo_dentro_do_modis": comum / max(fogo.size, 1), "modis_coberto_pelo_fogo": comum / max(modis.size, 1)})
        contagens.append(linha)
    pd.DataFrame(contagens).to_csv(base.saida(cfg, "tabelas") / "cicatrizes_fogo30.csv", index=False)
    teto, tau = int(cfg["historico"]["teto_anos"]), float(cfg["historico"]["tau_anos"])
    forma = (g.altura, g.largura)
    denominador = None
    for ano in base.anos_com_atributos(cfg):
        if all(base.existe(cfg, f"{p}_{ano}") for p in ("h30_desde", "h30_dec", "h30_ant", "h30_ent")):
            continue
        # Para prever 2026, por exemplo, o histórico pode usar cicatrizes até 2025. O fogo do
        # próprio ano é o que se quer prever. Queimas recentes recebem mais peso na soma
        # decaido.
        anteriores = [s for s in fontes if s < ano]
        if not anteriores:
            raise SystemExit(f"ERRO historico do MapBiomas Fogo: nenhum ano antes de {ano}")
        if min(anteriores) > ano - teto:
            raise SystemExit(f"ERRO historico do MapBiomas Fogo: {ano} precisa das cicatrizes desde {ano - teto}")
        ultimo = np.full(posicoes.size, -1, dtype=np.int16)
        decaido = np.zeros(posicoes.size, dtype=np.float32)
        for s in anteriores:
            idx = np.asarray(base.abrir(cfg, f"positivos_fogo_{s}"), dtype=np.int64)
            ultimo[idx] = s
            decaido[idx] += np.float32(np.exp(-(ano - s) / tau))
        desde = np.where(ultimo >= 0, np.minimum(ano - ultimo.astype(np.int32), teto), teto).astype(np.uint8)
        del ultimo
        anterior = np.zeros(posicoes.size, dtype=np.uint8)
        if ano - 1 in fontes:
            anterior[np.asarray(base.abrir(cfg, f"positivos_fogo_{ano - 1}"), dtype=np.int64)] = 1
        if denominador is None:
            denominador = base.abrir(cfg, "denominador_entorno", memoria=False)
        cheio = np.zeros(forma[0] * forma[1], dtype=np.float32)
        cheio[posicoes] = decaido
        entorno = _focal(cfg, cheio.reshape(forma), posicoes) / np.maximum(denominador, 1e-6)
        del cheio
        base.salvar(cfg, f"h30_desde_{ano}", desde)
        base.salvar(cfg, f"h30_dec_{ano}", decaido.astype(np.float16))
        base.salvar(cfg, f"h30_ant_{ano}", anterior)
        base.salvar(cfg, f"h30_ent_{ano}", entorno.astype(np.float16))
        mon(f"historico de 30 m do MapBiomas Fogo para {ano}: {int((desde < teto).sum())} pixels com fogo nos {teto} anos anteriores")
        del desde, decaido, anterior, entorno


# A preparação fixa a grade, alinha as fontes e grava os atributos e rótulos em arquivos
# intermediários. Armazem.matriz lê esses dados sob demanda. A etapa também prepara camadas de
# apoio, como as de clima, que ficam fora dos preditores de F30C.
ETAPAS = (grade, mapbiomas, desmatamento, estaticos, indices, rotulos, fogo30, clima)


def preparar(cfg: dict) -> dict:
    resumo = []
    for etapa in ETAPAS:
        mon = base.Monitor(cfg, f"preparar.{etapa.__name__}")
        etapa(cfg, mon)
        resumo.append(mon.resumo())
    base.salvar_json(base.saida(cfg) / "preparo.json", {"etapas": resumo, "grade": base.ler_json(base.arquivo_armazem(cfg, "grade.json"))})
    return {"etapas": resumo}
