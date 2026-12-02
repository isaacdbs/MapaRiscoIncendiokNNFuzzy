from __future__ import annotations

import time

import numpy as np
import pandas as pd
import rasterio
from sklearn.metrics import average_precision_score, roc_auc_score

from . import avaliacao, historico, interpolacao, r30_atributos as atr, r30_avaliacao as aval, r30_base as base, r30_treino as treino

DOMINIOS = ("acre", "retangulo")
DEFASAGENS = {0: "mesmo_ano", 1: "ano_anterior"}
CLASSES_900 = {1: "frac_floresta", 2: "frac_natural_nao_florestal", 3: "frac_agropecuaria", 4: "frac_nao_vegetada", 5: "frac_agua"}
NOVAS_900 = list(CLASSES_900.values()) + ["frac_desmatamento_recente", "dist_agua_30m_media"]
BASE_900 = ["veg", "dist_estrada", "dist_agua", "altitude", "ur_media_ano", "prec_acum_ano", "anos_desde_ultima_queima", "historico_decaido", "queimou_ano_anterior"]
VARIANTES_900 = {
    "v2_historico": BASE_900,
    "v2_historico_mais_mapbiomas": BASE_900 + NOVAS_900,
    "mapbiomas_no_lugar_da_veg": [c for c in BASE_900 if c != "veg"] + NOVAS_900,
}


def _ler(caminho, banda: int = 1) -> np.ndarray:
    with rasterio.open(caminho) as r:
        return r.read(banda)


def _fora_da_mascara(cfg: dict, arm: atr.Armazem, ano: int, defasagem: int, planas: np.ndarray, colunas) -> np.ndarray:
    X = np.full((planas.size, len(colunas)), np.nan, dtype=np.float32)
    if planas.size == 0:
        return X
    lon, lat = arm.grade.lonlat(planas)
    pesos = None
    for j, nome in enumerate(colunas):
        if nome == "veg":
            X[:, j] = _ler(base.professor(cfg, "mapbiomas", ano - defasagem)).ravel()[planas]
        elif nome == "dist_agua":
            X[:, j] = _ler(base.professor(cfg, "agua", ano - defasagem)).ravel()[planas]
        elif nome == "dist_estrada":
            X[:, j] = _ler(base.professor(cfg, "estradas")).ravel()[planas]
        elif nome == "altitude":
            with rasterio.open(base.professor(cfg, "altitude")) as r:
                t = r.transform
                col = np.floor((lon - t.c) / t.a).astype(np.int64)
                lin = np.floor((lat - t.f) / t.e).astype(np.int64)
                dentro = (col >= 0) & (col < r.width) & (lin >= 0) & (lin < r.height)
                valores = r.read(1).astype(np.float32)
                X[dentro, j] = valores[lin[dentro], col[dentro]]
                del valores
        elif nome in atr.CLIMA:
            if pesos is None:
                pesos = atr.pesos_clima(lon, lat, arm.transform_clima, arm.mascara_clima)
            chave, defasagem_clima = atr.CLIMA[nome]
            X[:, j] = interpolacao.interpolar(pesos, arm.clima[f"{chave}_{int(ano) - defasagem_clima}"])
        else:
            raise SystemExit(f"ERRO protocolo: coluna {nome} sem leitura fora da mascara")
    return X


def amostra_protocolo(cfg: dict, arm: atr.Armazem, ano: int, rotulo: str, defasagem: int, dominio: str, colunas) -> tuple[np.ndarray, np.ndarray, dict]:
    razao = int(cfg["protocolo"]["negativos_por_positivo"])
    positivos = np.sort(arm.positivos(ano, rotulo))
    k = razao * positivos.size
    semente = [int(cfg["semente"]), int(ano), razao, DOMINIOS.index(dominio), 5]
    if dominio == "acre":
        negativos = np.sort(treino._negativos(arm.n, k, positivos, semente))
        dentro, fora = negativos, np.empty(0, dtype=np.int64)
    else:
        total = arm.grade.largura * arm.grade.altura
        planas = treino._negativos(total, k, np.asarray(arm.posicoes[positivos], dtype=np.int64), semente)
        planas = np.sort(planas)
        j = np.minimum(np.searchsorted(arm.posicoes, planas), arm.n - 1)
        na_mascara = np.asarray(arm.posicoes[j], dtype=np.int64) == planas
        dentro, fora = j[na_mascara].astype(np.int64), planas[~na_mascara]
    indices = np.concatenate([positivos, dentro])
    ordem = np.argsort(indices, kind="stable")
    X_dentro = np.empty((indices.size, len(colunas)), dtype=np.float32)
    X_dentro[ordem] = arm.matriz(ano, indices[ordem], colunas, defasagem_mb=defasagem)
    X = np.concatenate([X_dentro, _fora_da_mascara(cfg, arm, ano, defasagem, fora, colunas)])
    y = np.concatenate([np.ones(positivos.size, np.uint8), np.zeros(dentro.size + fora.size, np.uint8)])
    info = {"positivos": int(positivos.size), "negativos": int(dentro.size + fora.size), "negativos_fora_do_acre": int(fora.size), "fracao_negativos_fora_do_acre": float(fora.size / max(dentro.size + fora.size, 1))}
    return X, y, info


def protocolo(cfg: dict, arm: atr.Armazem, mon: base.Monitor) -> pd.DataFrame:
    destino = base.saida(cfg, "tabelas") / "protocolo_30m.csv"
    pc = cfg["protocolo"]
    ano_treino, ano_teste, limiar = int(pc["ano_treino"]), int(pc["ano_teste"]), float(pc["limiar"])
    colunas = list(cfg["grupos"]["A"])
    feitas = pd.read_csv(destino) if destino.exists() else pd.DataFrame(columns=["rotulo", "mapbiomas", "negativos_de"])
    _, _, meta = treino.amostra_avaliacao(cfg, arm, ano_teste)
    indices_av = np.load(treino._prefixo(cfg, "avaliacao", ano_teste) + "_indices.npy").astype(np.int64)
    realistas = {}
    for rotulo in atr.TIPOS_ROTULO:
        for defasagem, nome_defasagem in DEFASAGENS.items():
            for dominio in DOMINIOS:
                if ((feitas["rotulo"] == rotulo) & (feitas["mapbiomas"] == nome_defasagem) & (feitas["negativos_de"] == dominio)).any():
                    continue
                inicio = time.perf_counter()
                Xtr, ytr, info_tr = amostra_protocolo(cfg, arm, ano_treino, rotulo, defasagem, dominio, colunas)
                modelo = treino.ajustar(treino.criar(cfg, "XGBoost", dict(pc["parametros"]), colunas), Xtr, ytr)
                del Xtr, ytr
                Xte, yte, info_te = amostra_protocolo(cfg, arm, ano_teste, rotulo, defasagem, dominio, colunas)
                p = treino.prever(modelo, Xte)
                classe = avaliacao.relatorio_classificacao(yte, (p >= limiar).astype(np.int64))
                if defasagem not in realistas:
                    realistas[defasagem] = arm.matriz(ano_teste, indices_av, colunas, defasagem_mb=defasagem)
                y_real = arm.rotulo(ano_teste, indices_av, rotulo).astype(np.int64)
                p_real = treino.prever(modelo, realistas[defasagem])
                linha = {
                    "rotulo": rotulo, "mapbiomas": nome_defasagem, "negativos_de": dominio, "ano_treino": ano_treino, "ano_teste": ano_teste,
                    "negativos_por_positivo": int(pc["negativos_por_positivo"]), "colunas": "+".join(colunas),
                    "positivos_treino": info_tr["positivos"], "negativos_treino": info_tr["negativos"], "fracao_negativos_fora_do_acre": info_tr["fracao_negativos_fora_do_acre"],
                    "positivos_teste": info_te["positivos"], "negativos_teste": info_te["negativos"],
                    "roc_auc_teste_amostrado": float(roc_auc_score(yte, p)), "pr_auc_teste_amostrado": float(average_precision_score(yte, p)),
                    "limiar": limiar, "acuracia_no_limiar": classe["acuracia"], "precisao_1_no_limiar": classe["precisao_1"], "revocacao_1_no_limiar": classe["revocacao_1"], "f1_1_no_limiar": classe["f1_1"],
                    "VP": classe["VP"], "FN": classe["FN"], "FP": classe["FP"], "VN": classe["VN"],
                    "n_realista": int(y_real.size), "fracao_realista": float(meta["fracao"]), "prevalencia_realista": float(y_real.mean()),
                }
                linha.update({f"{k}_realista": v for k, v in treino.metricas(y_real, p_real, meta["fracao"]).items() if k in ("roc_auc", "pr_auc", "pr_auc_sobre_prevalencia", "captura_1%", "captura_5%", "captura_10%")})
                linha["segundos"] = round(time.perf_counter() - inicio, 1)
                treino.anexar(destino, linha)
                mon(f"protocolo {rotulo} {nome_defasagem} {dominio}: ROC amostrado={linha['roc_auc_teste_amostrado']:.3f} ROC realista={linha['roc_auc_realista']:.3f} PR realista={linha['pr_auc_realista']:.4f}")
                del Xte, yte, p, p_real, modelo
    return pd.read_csv(destino)


def _agregados900(cfg: dict, arm: atr.Armazem, ano: int, n900: int) -> dict[str, np.ndarray]:
    caminho = base.grande(cfg, "exp900") / f"agregados_{int(ano)}.npz"
    if caminho.exists():
        dados = np.load(caminho)
        return {k: dados[k] for k in dados.files}
    contagem = aval.cobertura900(cfg, arm).astype(np.float64)
    classes = np.zeros(n900 * 5, dtype=np.float64)
    desmat = np.zeros(n900, dtype=np.float64)
    agua = np.zeros(n900, dtype=np.float64)
    mb = arm.coluna(f"mb_{int(ano) - 1}")
    dm = arm.coluna(f"desmat_{int(ano)}")
    ag = arm.coluna(f"agua_{int(ano) - 1}")
    passo = int(cfg["bloco_pixels"])
    for ini in range(0, arm.n, passo):
        fatia = slice(ini, min(ini + passo, arm.n))
        i9 = np.asarray(arm.idx900[fatia], dtype=np.int64)
        classe = np.asarray(mb[fatia], dtype=np.int64)
        ok = (i9 >= 0) & (classe >= 1) & (classe <= 5)
        classes += np.bincount(i9[ok] * 5 + classe[ok] - 1, minlength=classes.size)
        ok9 = i9 >= 0
        desmat += np.bincount(i9[ok9], weights=np.asarray(dm[fatia], dtype=np.float64)[ok9], minlength=n900)
        agua += np.bincount(i9[ok9], weights=np.asarray(ag[fatia], dtype=np.float64)[ok9], minlength=n900)
    with np.errstate(invalid="ignore", divide="ignore"):
        saida = {nome: np.where(contagem > 0, classes.reshape(n900, 5)[:, k - 1] / contagem, np.nan) for k, nome in CLASSES_900.items()}
        saida["frac_desmatamento_recente"] = np.where(contagem > 0, desmat / contagem, np.nan)
        saida["dist_agua_30m_media"] = np.where(contagem > 0, agua / contagem, np.nan)
    np.savez(caminho, **saida)
    return saida


def exp900(cfg: dict, arm: atr.Armazem, mon: base.Monitor) -> pd.DataFrame:
    destino = base.saida(cfg, "tabelas") / "exp900_mapbiomas.csv"
    est = pd.read_parquet(base.no_projeto(cfg["estatica_900m"]))
    n900 = len(est)
    anos_cicatriz = sorted(int(c.split("_")[1]) for c in est.columns if c.startswith("queimou_"))
    queimadas = historico.queimadas_da_base(est, tuple(anos_cicatriz))
    pesos = atr.pesos_clima(est["lon"].to_numpy(dtype=np.float64), est["lat"].to_numpy(dtype=np.float64), arm.transform_clima, arm.mascara_clima)
    teto, tau = int(cfg["historico"]["teto_anos"]), float(cfg["historico"]["tau_anos"])
    cache = {}

    def matriz(ano: int) -> pd.DataFrame:
        if ano not in cache:
            tabela = est[["veg", "dist_estrada", "dist_agua", "altitude"]].astype(np.float64).copy()
            tabela["ur_media_ano"] = interpolacao.interpolar(pesos, arm.clima[f"ur_ano_{ano - 1}"])
            tabela["prec_acum_ano"] = interpolacao.interpolar(pesos, arm.clima[f"prec_ano_{ano - 1}"])
            for nome, valores in historico.atributos(queimadas, ano, teto, tau).items():
                tabela[nome] = valores
            for nome, valores in _agregados900(cfg, arm, ano, n900).items():
                tabela[nome] = valores
            cache[ano] = tabela.astype(np.float32)
        return cache[ano]

    feitas = pd.read_csv(destino) if destino.exists() else pd.DataFrame(columns=["ano", "variante"])
    anos_base = [a for a in cfg["anos_trabalho"]]
    for ano in cfg["anos_rolantes"]:
        anos = [a for a in anos_base if a < ano]
        for variante, colunas in VARIANTES_900.items():
            if ((feitas["ano"].astype(int) == int(ano)) & (feitas["variante"] == variante)).any():
                continue
            inicio = time.perf_counter()
            X = np.concatenate([matriz(a)[colunas].to_numpy() for a in anos])
            y = np.concatenate([queimadas[a].astype(np.uint8) for a in anos])
            modelo = treino.ajustar(treino.criar(cfg, "XGBoost", dict(cfg["parametros_cenarios"]), colunas), X, y)
            p = treino.prever(modelo, matriz(ano)[colunas].to_numpy())
            linha = {"ano": int(ano), "variante": variante, "treino": f"{anos[0]}-{anos[-1]}", "linhas_treino": int(y.size), "colunas": "+".join(colunas), **treino.metricas(queimadas[ano].astype(np.int64), p, 1.0), "segundos": round(time.perf_counter() - inicio, 1)}
            treino.anexar(destino, linha)
            mon(f"exp900 {ano} {variante}: pr_auc={linha['pr_auc']:.5f} roc={linha['roc_auc']:.4f}")
            del X, y, modelo, p
    return pd.read_csv(destino)
