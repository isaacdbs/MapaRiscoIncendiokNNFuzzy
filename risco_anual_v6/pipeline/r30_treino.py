from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from . import avaliacao, modelos, r30_atributos as atr, r30_base as base

AREAS = (1, 5, 10)
DDL = """
CREATE TABLE IF NOT EXISTS candidatos (modelo TEXT, cenario TEXT, janela INTEGER, razao INTEGER, parametros TEXT, pr_auc_media REAL, pr_auc_desvio REAL, roc_auc_media REAL, pr_auc_pastas TEXT, anos_validados TEXT, segundos REAL, gravado_em TEXT, PRIMARY KEY (modelo, cenario, janela, razao, parametros));
CREATE TABLE IF NOT EXISTS vencedores (modelo TEXT, cenario TEXT, janela INTEGER, razao INTEGER, parametros TEXT, pr_auc_media REAL, gravado_em TEXT, PRIMARY KEY (modelo, cenario, janela, razao));
CREATE TABLE IF NOT EXISTS pastas (modelo TEXT, cenario TEXT, janela INTEGER, razao INTEGER, parametros TEXT, pasta INTEGER, pr_auc REAL, roc_auc REAL, segundos REAL, gravado_em TEXT, PRIMARY KEY (modelo, cenario, janela, razao, parametros, pasta));
"""


def colunas_do_cenario(cfg: dict, cenario: str) -> list[str]:
    return [c for g in cfg["cenarios"][cenario] for c in cfg["grupos"][g]]


def _negativos(n: int, k: int, positivos: np.ndarray, semente: list[int]) -> np.ndarray:
    rng = np.random.default_rng(semente)
    estado = np.zeros(int(n), dtype=np.int8)
    estado[np.asarray(positivos, dtype=np.int64)] = 1
    livres = int(n) - int(np.count_nonzero(estado))
    k = int(k)
    if k > livres:
        raise SystemExit(f"ERRO amostra: pedidos {k} sem queima, mas so ha {livres}")
    if k >= 0.5 * livres:
        return rng.permutation(np.flatnonzero(estado == 0))[:k]
    total = 0
    while total < k:
        candidatos = rng.integers(0, int(n), size=int((k - total) * 1.1) + 1000)
        candidatos = candidatos[estado[candidatos] == 0]
        estado[candidatos] = 2
        total = int(np.count_nonzero(estado == 2))
    return rng.permutation(np.flatnonzero(estado == 2))[:k]


def _prefixo(cfg: dict, tipo: str, ano: int) -> str:
    return str(base.grande(cfg, "amostras") / f"{tipo}_{int(ano)}")


def rotulo_treino(cfg: dict) -> str:
    return str(cfg.get("rotulo_treino", "corrigido"))


def amostra_treino(cfg: dict, arm: atr.Armazem, ano: int) -> tuple[np.ndarray, np.ndarray, dict]:
    prefixo = _prefixo(cfg, "treino", ano)
    if not os.path.exists(prefixo + "_meta.json"):
        razao = max(int(v) for v in cfg["razao_por_modelo"].values())
        todos = arm.positivos(ano, rotulo_treino(cfg))
        fracao = float(cfg.get("fracao_positivos", 1.0))
        if not 0 < fracao <= 1:
            raise SystemExit(f"ERRO fracao_positivos deve estar em (0, 1]; recebido {fracao}")
        if fracao < 1.0:
            sorteio = np.random.default_rng([int(cfg["semente"]), int(ano), 3])
            positivos = np.sort(sorteio.choice(todos, size=max(1, int(round(fracao * todos.size))), replace=False))
        else:
            positivos = todos
        # O sorteio dos negativos exclui todos os pixels queimados, inclusive os positivos que
        # ficaram fora da amostra de treino.
        k = int(min(razao * positivos.size, arm.n - todos.size))
        negativos = _negativos(arm.n, k, todos, [int(cfg["semente"]), int(ano), razao])
        indices = np.concatenate([positivos, negativos])
        ordem = np.argsort(indices, kind="stable")
        colunas = atr.todas_as_colunas(cfg)
        ordenada = arm.matriz(ano, indices[ordem], colunas)
        X = np.empty_like(ordenada)
        X[ordem] = ordenada
        del ordenada
        y = np.concatenate([np.ones(positivos.size, np.uint8), np.zeros(k, np.uint8)])
        np.save(prefixo + "_X.npy", X)
        np.save(prefixo + "_y.npy", y)
        np.save(prefixo + "_indices.npy", indices.astype(np.int32))
        meta = {"ano": int(ano), "rotulo": rotulo_treino(cfg), "positivos": int(positivos.size), "positivos_total": int(todos.size), "negativos": k, "razao_maxima": razao, "negativos_disponiveis": int(arm.n - todos.size), "colunas": colunas}
        base.salvar_json(Path(prefixo + "_meta.json"), meta)
    meta = base.ler_json(prefixo + "_meta.json")
    return np.load(prefixo + "_X.npy", mmap_mode="r"), np.load(prefixo + "_y.npy", mmap_mode="r"), meta


# Cada pixel tem a mesma chance de entrar, independentemente de ter queimado. Isso permite
# avaliar o modelo com uma frequência de queima próxima da encontrada no estado.
def amostra_avaliacao(cfg: dict, arm: atr.Armazem, ano: int) -> tuple[np.ndarray, np.ndarray, dict]:
    prefixo = _prefixo(cfg, "avaliacao", ano)
    if not os.path.exists(prefixo + "_meta.json"):
        rng = np.random.default_rng([int(cfg["semente"]), int(ano), 11])
        fracao = float(cfg["fracao_avaliacao"])
        partes, passo = [], 20_000_000
        for ini in range(0, arm.n, passo):
            partes.append(np.flatnonzero(rng.random(min(passo, arm.n - ini)) < fracao) + ini)
        indices = np.concatenate(partes)
        colunas = atr.todas_as_colunas(cfg)
        np.save(prefixo + "_X.npy", arm.matriz(ano, indices, colunas))
        np.save(prefixo + "_y.npy", arm.rotulo(ano, indices, rotulo_treino(cfg)))
        np.save(prefixo + "_indices.npy", indices.astype(np.int32))
        base.salvar_json(Path(prefixo + "_meta.json"), {"ano": int(ano), "n": int(indices.size), "fracao": float(indices.size / arm.n), "colunas": colunas})
    meta = base.ler_json(prefixo + "_meta.json")
    return np.load(prefixo + "_X.npy", mmap_mode="r"), np.load(prefixo + "_y.npy", mmap_mode="r"), meta


LINHAS_POR_COPIA = 2_000_000
THREADS_COPIA = 8


def _copiar(tarefas: list[tuple]) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def copiar(tarefa) -> None:
        origem, a, b, j, destino, d = tarefa
        destino[d:d + (b - a)] = np.asarray(origem[a:b])[:, j]

    pedacos = []
    for origem, linhas, j, destino, inicio in tarefas:
        for a in range(0, linhas, LINHAS_POR_COPIA):
            b = min(a + LINHAS_POR_COPIA, linhas)
            pedacos.append((origem, a, b, j, destino, inicio + a))
    with ThreadPoolExecutor(max_workers=THREADS_COPIA) as executor:
        list(executor.map(copiar, pedacos))


def dados_treino(cfg: dict, arm: atr.Armazem, anos, colunas, razao: int) -> tuple[np.ndarray, np.ndarray, float]:
    todas = atr.todas_as_colunas(cfg)
    j = [todas.index(c) for c in colunas]
    partes = []
    for ano in anos:
        X, y, meta = amostra_treino(cfg, arm, ano)
        linhas = meta["positivos"] + int(min(int(razao) * meta["positivos"], meta["negativos"]))
        partes.append((X, y, linhas, meta))
    total = sum(p[2] for p in partes)
    Xs = np.empty((total, len(j)), dtype=np.float32)
    ys = np.empty(total, dtype=np.uint8)
    tarefas = []
    inicio, mantidos, disponiveis, positivos_mantidos, positivos_todos = 0, 0, 0, 0, 0
    for X, y, linhas, meta in partes:
        tarefas.append((X, linhas, j, Xs, inicio))
        ys[inicio:inicio + linhas] = y[:linhas]
        inicio += linhas
        mantidos += linhas - meta["positivos"]
        disponiveis += meta["negativos_disponiveis"]
        positivos_mantidos += meta["positivos"]
        positivos_todos += meta.get("positivos_total", meta["positivos"])
    _copiar(tarefas)
    # beta divide a fração de negativos mantidos pela fração de positivos mantidos. Esses dois
    # grupos entram na amostra em proporções diferentes. corrigir_prior usa esse fator ao
    # prever.
    return Xs, ys, (mantidos / disponiveis) / (positivos_mantidos / max(positivos_todos, 1))


def dados_avaliacao(cfg: dict, arm: atr.Armazem, ano: int, colunas) -> tuple[np.ndarray, np.ndarray, dict]:
    todas = atr.todas_as_colunas(cfg)
    X, y, meta = amostra_avaliacao(cfg, arm, ano)
    j = [todas.index(c) for c in colunas]
    Xa = np.empty((X.shape[0], len(j)), dtype=np.float32)
    _copiar([(X, X.shape[0], j, Xa, 0)])
    return Xa, np.asarray(y).astype(np.int64), meta


# O Random Forest desta rodada usa o XGBoost para construir grupos de árvores em paralelo.
# por_lote limita quantas árvores são ajustadas em cada chamada.
class FlorestaEmLotes:
    def __init__(self, parametros: dict, colunas, semente: int, dispositivo: str, por_lote: int, categorica: bool):
        self.parametros = dict(parametros)
        self.colunas = list(colunas)
        self.semente = int(semente)
        self.dispositivo = dispositivo
        self.por_lote = max(1, int(por_lote))
        self.categorica = bool(categorica)
        self.florestas = []
        self.dispositivo_usado = None

    def _params(self, dispositivo: str, arvores: int, k: int) -> dict:
        nomes = {"learning_rate": "eta", "reg_lambda": "lambda"}
        saida = {"objective": "binary:logistic", "tree_method": "hist", "device": dispositivo, "eta": 1.0, "lambda": 1e-5, "subsample": 0.8, "colsample_bynode": 0.8, "num_parallel_tree": int(arvores), "seed": self.semente + 7919 * k, "nthread": int(os.cpu_count() or 16), "max_bin": 256}
        for chave, valor in self.parametros.items():
            if chave != "n_estimators":
                saida[nomes.get(chave, chave)] = valor
        return saida

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FlorestaEmLotes":
        import xgboost

        tipos = ["c" if c == "veg" and self.categorica else "q" for c in self.colunas]
        matriz = xgboost.QuantileDMatrix(X, label=y, feature_names=self.colunas, feature_types=tipos, enable_categorical=self.categorica, max_bin=256, nthread=int(os.cpu_count() or 16))
        total = int(self.parametros.get("n_estimators", 100))
        dispositivo = self.dispositivo
        self.florestas = []
        for k, ini in enumerate(range(0, total, self.por_lote)):
            arvores = min(self.por_lote, total - ini)
            try:
                floresta = xgboost.train(self._params(dispositivo, arvores, k), matriz, num_boost_round=1)
            except xgboost.core.XGBoostError as erro:
                if dispositivo == "cpu":
                    raise
                print(f"AVISO floresta na GPU falhou ({str(erro).splitlines()[0][:200]}); seguindo na CPU", flush=True)
                gc.collect()
                dispositivo = "cpu"
                floresta = xgboost.train(self._params(dispositivo, arvores, k), matriz, num_boost_round=1)
            floresta.set_param({"device": "cpu", "nthread": int(os.cpu_count() or 16)})
            self.florestas.append((floresta, arvores))
        self.dispositivo_usado = dispositivo
        del matriz
        gc.collect()
        return self

    def margem_lotes(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=np.float32)
        total = float(sum(n for _, n in self.florestas))
        saida = np.zeros(X.shape[0], dtype=np.float64)
        for floresta, n in self.florestas:
            saida += (n / total) * np.asarray(floresta.inplace_predict(X, predict_type="margin"), dtype=np.float64)
        return saida

    def unificar(self):
        import xgboost

        total = float(sum(n for _, n in self.florestas))
        modelo_base, arvores, bases = None, [], set()
        for floresta, n in self.florestas:
            modelo = json.loads(floresta.save_raw("json"))
            bases.add(str(modelo["learner"]["learner_model_param"]["base_score"]))
            fator = n / total
            for arvore in modelo["learner"]["gradient_booster"]["model"]["trees"]:
                folhas = [i for i, filho in enumerate(arvore["left_children"]) if filho == -1]
                for chave in ("split_conditions", "base_weights"):
                    valores = arvore.get(chave)
                    if valores:
                        for i in folhas:
                            valores[i] = float(valores[i]) * fator
                arvores.append(arvore)
            if modelo_base is None:
                modelo_base = modelo
        if len(bases) != 1:
            raise ValueError(f"lotes com base_score diferentes: {bases}")
        gb = modelo_base["learner"]["gradient_booster"]["model"]
        for k, arvore in enumerate(arvores):
            arvore["id"] = k
        gb["trees"] = arvores
        gb["tree_info"] = [0] * len(arvores)
        gb["iteration_indptr"] = [0, len(arvores)]
        for chave in ("num_trees", "num_parallel_tree"):
            if chave in gb.get("gbtree_model_param", {}):
                gb["gbtree_model_param"][chave] = str(len(arvores))
        unico = xgboost.Booster()
        unico.load_model(bytearray(json.dumps(modelo_base).encode("utf-8")))
        return unico

    def preparar_previsao(self, dispositivo: str, amostra: np.ndarray) -> bool:
        import xgboost

        self._unico = None
        try:
            unico = self.unificar()
        except (ValueError, KeyError, xgboost.core.XGBoostError) as erro:
            print(f"AVISO floresta nao unificada ({erro}); previsao continua por lotes na CPU", flush=True)
            return False
        amostra = np.ascontiguousarray(amostra, dtype=np.float32)
        esperado = self.margem_lotes(amostra)
        unico.set_param({"device": dispositivo, "nthread": int(os.cpu_count() or 16)})
        self._unico, self._dispositivo_previsao = unico, dispositivo
        obtido = self._margem_unica(amostra)
        diferenca = float(np.max(np.abs(obtido - esperado)))
        if not diferenca < 1e-3:
            print(f"AVISO floresta unificada difere dos lotes em {diferenca:.2e}; previsao continua por lotes na CPU", flush=True)
            self._unico = None
            return False
        print(f"floresta unificada em {len(json.loads(unico.save_raw('json'))['learner']['gradient_booster']['model']['trees'])} arvores no dispositivo {dispositivo} (diferenca maxima {diferenca:.1e})", flush=True)
        return True

    def _margem_unica(self, X: np.ndarray) -> np.ndarray:
        import xgboost

        tipos = ["c" if c == "veg" and self.categorica else "q" for c in self.colunas]
        matriz = xgboost.DMatrix(np.ascontiguousarray(X, dtype=np.float32), feature_names=self.colunas, feature_types=tipos, enable_categorical=self.categorica, nthread=int(os.cpu_count() or 16))
        return np.asarray(self._unico.predict(matriz, output_margin=True), dtype=np.float64)

    def margem(self, X: np.ndarray) -> np.ndarray:
        if getattr(self, "_unico", None) is not None:
            return self._margem_unica(X)
        return self.margem_lotes(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.margem(X)))
        return np.column_stack([1.0 - p, p])

    def __getstate__(self) -> dict:
        estado = dict(self.__dict__)
        estado.pop("_unico", None)
        return estado


def criar(cfg: dict, nome: str, parametros: dict, colunas) -> object:
    opcoes = dict(cfg["modelagem"])
    if nome == "RandomForest":
        categorica = bool(opcoes["veg_categorica"]) and "veg" in colunas
        return FlorestaEmLotes(parametros, colunas, int(cfg["semente"]), opcoes["dispositivo_xgboost"], int(opcoes.get("arvores_por_lote", 5)), categorica)
    return modelos.criar(nome, parametros, int(cfg["semente"]), list(colunas), opcoes)


def ajustar(estimador: object, X: np.ndarray, y: np.ndarray) -> object:
    import xgboost

    if not isinstance(estimador, xgboost.XGBModel):
        return estimador.fit(X, y)
    try:
        estimador.fit(X, y)
    except xgboost.core.XGBoostError as erro:
        if estimador.get_params().get("device", "cpu") == "cpu":
            raise
        print(f"AVISO ajuste na GPU falhou ({str(erro).splitlines()[0][:300]}); refazendo na CPU", flush=True)
        gc.collect()
        estimador.set_params(device="cpu")
        estimador.fit(X, y)
    estimador.set_params(device="cpu")
    return estimador


def prever(modelo: object, X: np.ndarray, passo: int = 4_000_000) -> np.ndarray:
    saida = np.empty(X.shape[0], dtype=np.float64)
    for ini in range(0, X.shape[0], passo):
        saida[ini:ini + passo] = modelo.predict_proba(X[ini:ini + passo])[:, 1]
    return saida


def _curva(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordem = np.argsort(-p, kind="stable")
    y_ordem = y[ordem]
    p_ordem = p[ordem]
    fins = np.r_[np.flatnonzero(np.diff(p_ordem)), y_ordem.size - 1]
    vp = np.cumsum(y_ordem, dtype=np.float64)[fins]
    fp = (fins + 1).astype(np.float64) - vp
    return ordem, vp, fp


def pr_roc(y: np.ndarray, p: np.ndarray) -> tuple[float, float, np.ndarray]:
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, dtype=np.float64)
    ordem, vp, fp = _curva(y, p)
    positivos, negativos = vp[-1], fp[-1]
    if positivos == 0 or negativos == 0:
        return float("nan"), float("nan"), ordem
    precisao = vp / (vp + fp)
    revocacao = vp / positivos
    pr = float(np.sum(np.diff(np.r_[0.0, revocacao]) * precisao))
    tpr = np.r_[0.0, revocacao]
    fpr = np.r_[0.0, fp / negativos]
    roc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    return pr, roc, ordem


def metricas(y: np.ndarray, p: np.ndarray, fracao: float) -> dict:
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, dtype=np.float64)
    pr, roc, ordem = pr_roc(y, p)
    linha = {"n": int(y.size), "positivos": int(y.sum()), "prevalencia": float(y.mean()), "pr_auc": pr, "roc_auc": roc, "pr_auc_sobre_prevalencia": float(pr / y.mean()), "brier": float(np.mean((p - y) ** 2)), "queimadas_esperadas": float(p.sum() / fracao), "queimadas_observadas": float(y.sum() / fracao)}
    for area in AREAS:
        k = max(1, int(round(y.size * area / 100)))
        linha[f"captura_{area}%"] = float(y[ordem[:k]].sum() / y.sum())
    return linha


def _banco(cfg: dict) -> sqlite3.Connection:
    con = sqlite3.connect(base.saida(cfg) / "parametros_30m.sqlite", timeout=60)
    con.executescript(DDL)
    return con


def vencedor(cfg: dict, modelo: str, cenario: str, janela: int) -> dict:
    razao = int(cfg["razao_por_modelo"][modelo])
    with _banco(cfg) as con:
        linha = con.execute("SELECT parametros FROM vencedores WHERE modelo=? AND cenario=? AND janela=? AND razao=?", (modelo, cenario, int(janela), razao)).fetchone()
    if linha is None:
        raise SystemExit(f"ERRO sem parametros no banco para {modelo} {cenario} <={janela}; rode: treinar_risco_30m.py validar --modelo {modelo}")
    return json.loads(linha[0])


def validar(cfg: dict, arm: atr.Armazem, modelo: str, cenario: str, janela: int, mon: base.Monitor, refazer: bool = False) -> None:
    razao = int(cfg["razao_por_modelo"][modelo])
    con = _banco(cfg)
    if not refazer and con.execute("SELECT 1 FROM vencedores WHERE modelo=? AND cenario=? AND janela=? AND razao=?", (modelo, cenario, int(janela), razao)).fetchone():
        print(f"PULADO {modelo} {cenario} <={janela}: ja existe no banco (use --refazer)", flush=True)
        return
    anos = [a for a in cfg["anos_trabalho"] if a <= int(janela)]
    validados = anos[-int(cfg["cv"]["pastas"]):]
    colunas = colunas_do_cenario(cfg, cenario)
    mon(f"{modelo} {cenario} <={janela}: anos {anos[0]}-{anos[-1]}, pastas {validados} (1:{razao})")
    chave = (modelo, cenario, int(janela), razao)
    if refazer:
        con.execute("DELETE FROM pastas WHERE modelo=? AND cenario=? AND janela=? AND razao=?", chave)
        con.commit()
    textos = [json.dumps(p, sort_keys=True) for p in ParameterGrid(list(cfg["espacos"][modelo]))]
    pendentes = [t for t in textos if refazer or not con.execute("SELECT 1 FROM candidatos WHERE modelo=? AND cenario=? AND janela=? AND razao=? AND parametros=?", (*chave, t)).fetchone()]
    # Cada divisão da validação reserva um ano para medir os candidatos. O treino usa os
    # demais anos da janela, inclusive posteriores ao reservado, quando houver. Em rolante, a
    # amostra de treino é sempre anterior ao ano avaliado.
    for fora in validados:
        faltam = [t for t in pendentes if not con.execute("SELECT 1 FROM pastas WHERE modelo=? AND cenario=? AND janela=? AND razao=? AND parametros=? AND pasta=?", (*chave, t, int(fora))).fetchone()]
        if not faltam:
            continue
        X, y, _ = dados_treino(cfg, arm, [a for a in anos if a != fora], colunas, razao)
        Xa, ya, _ = dados_avaliacao(cfg, arm, fora, colunas)
        mon(f"{modelo} {cenario} <={janela} pasta {fora}: {y.size} linhas de treino, {ya.size} de avaliacao, {len(faltam)} candidatos")
        for texto in faltam:
            inicio = time.perf_counter()
            estimador = ajustar(criar(cfg, modelo, json.loads(texto), colunas), X, y)
            pr, roc, _ = pr_roc(ya, prever(estimador, Xa))
            del estimador
            segundos = time.perf_counter() - inicio
            con.execute("INSERT OR REPLACE INTO pastas VALUES (?,?,?,?,?,?,?,?,?,?)", (*chave, texto, int(fora), pr, roc, segundos, datetime.now().isoformat(timespec="seconds")))
            con.commit()
            mon(f"{modelo} {cenario} <={janela} pasta {fora} {texto} pr_auc={pr:.5f} roc={roc:.4f} ({segundos:.0f} s)")
        del X, y, Xa, ya
        gc.collect()
    for texto in pendentes:
        linhas = con.execute("SELECT pasta, pr_auc, roc_auc, segundos FROM pastas WHERE modelo=? AND cenario=? AND janela=? AND razao=? AND parametros=? ORDER BY pasta", (*chave, texto)).fetchall()
        if [int(r[0]) for r in linhas] != [int(a) for a in validados]:
            raise SystemExit(f"ERRO validacao {modelo} {cenario} <={janela} {texto}: pastas gravadas {[r[0] for r in linhas]}, esperadas {validados}")
        prs, rocs = [float(r[1]) for r in linhas], [float(r[2]) for r in linhas]
        con.execute("INSERT OR REPLACE INTO candidatos VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (*chave, texto, float(np.mean(prs)), float(np.std(prs)), float(np.mean(rocs)), json.dumps(prs), json.dumps(validados), float(sum(r[3] for r in linhas)), datetime.now().isoformat(timespec="seconds")))
        con.commit()
        mon(f"{modelo} {cenario} <={janela} {texto} pr_auc={np.mean(prs):.5f}+-{np.std(prs):.5f}")
    melhor = con.execute("SELECT parametros, pr_auc_media FROM candidatos WHERE modelo=? AND cenario=? AND janela=? AND razao=? ORDER BY pr_auc_media DESC LIMIT 1", (modelo, cenario, int(janela), razao)).fetchone()
    con.execute("INSERT OR REPLACE INTO vencedores VALUES (?,?,?,?,?,?,?)", (modelo, cenario, int(janela), razao, melhor[0], melhor[1], datetime.now().isoformat(timespec="seconds")))
    con.commit()
    con.close()
    mon(f"vencedor {modelo} {cenario} <={janela}: {melhor[0]} pr_auc={melhor[1]:.5f}")


def exportar_banco(cfg: dict) -> None:
    with _banco(cfg) as con:
        for tabela in ("candidatos", "vencedores"):
            pd.read_sql_query(f"SELECT * FROM {tabela}", con).to_csv(base.saida(cfg, "tabelas") / f"banco_{tabela}.csv", index=False)


def janela_do_ano(cfg: dict, modelo: str, ano: int) -> int:
    janelas = cfg["janela_cv"]
    if modelo == cfg["modelo_principal"] and str(int(ano)) in janelas:
        return int(janelas[str(int(ano))])
    return int(janelas["padrao"])


def janelas_do_modelo(cfg: dict, modelo: str) -> list[int]:
    return sorted({janela_do_ano(cfg, modelo, a) for a in cfg["anos_rolantes"]})


def arquivo_modelo(cfg: dict, modelo: str, cenario: str, ano: int) -> Path:
    return base.grande(cfg, "modelos") / f"{modelo}_{cenario}_{int(ano)}.joblib"


def arquivo_predicao_rolante(cfg: dict, modelo: str, cenario: str, ano: int) -> Path:
    return base.grande(cfg, "rolante") / f"p_{modelo}_{cenario}_{int(ano)}.npy"


# Salva o estimador junto com o período de treino, as colunas e beta. Na etapa mapas, esse
# conjunto permite aplicar ao Acre o mesmo modelo que foi ajustado na amostra.
def treinar_previsao(cfg: dict, arm: atr.Armazem, modelo: str, cenario: str, mon: base.Monitor) -> list[Path]:
    import joblib

    razao = int(cfg["razao_por_modelo"][modelo])
    colunas = colunas_do_cenario(cfg, cenario)
    saidas = []
    for ano in base.anos_previsao(cfg):
        destino = arquivo_modelo(cfg, modelo, cenario, ano)
        saidas.append(destino)
        if destino.exists():
            continue
        janela = janela_do_ano(cfg, modelo, ano)
        params = vencedor(cfg, modelo, cenario, janela)
        anos = [a for a in cfg["anos_trabalho"] if a < ano]
        X, y, beta = dados_treino(cfg, arm, anos, colunas, razao)
        inicio = time.perf_counter()
        estimador = ajustar(criar(cfg, modelo, params, colunas), X, y)
        linhas, positivos = int(y.size), int(y.sum())
        del X, y
        joblib.dump({"modelo": estimador, "colunas": colunas, "beta": beta, "parametros": params, "anos": anos, "razao": razao, "cenario": cenario, "nome": modelo, "linhas_treino": linhas, "queimadas_treino": positivos}, destino)
        mon(f"modelo de previsao {modelo} {cenario} {ano}: treino {anos[0]}-{anos[-1]}, {linhas} linhas, {positivos} queimadas ({time.perf_counter() - inicio:.0f} s)")
        del estimador
        gc.collect()
    return saidas


def anos_feitos(caminho: Path, **filtros) -> set[int]:
    if not caminho.exists():
        return set()
    tabela = pd.read_csv(caminho)
    for coluna, valor in filtros.items():
        tabela = tabela[tabela[coluna].astype(str) == str(valor)]
    return {int(a) for a in tabela["ano"]}


def anexar(caminho: Path, linha: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = pd.DataFrame([linha])
    if caminho.exists():
        novo = pd.concat([pd.read_csv(caminho), novo], ignore_index=True)
    temporario = caminho.with_name(caminho.stem + ".parcial.csv")
    novo.to_csv(temporario, index=False)
    temporario.replace(caminho)


METRICAS_EXTRAS = ("positivos", "prevalencia", "pr_auc", "roc_auc", "pr_auc_sobre_prevalencia", "captura_1%", "captura_5%", "captura_10%")


def rotulos_avaliacao(cfg: dict, arm: atr.Armazem, ano: int) -> dict[str, np.ndarray]:
    prefixo = _prefixo(cfg, "avaliacao", ano)
    saida, indices = {}, None
    for tipo in ("corrigido", "fogo"):
        if tipo == rotulo_treino(cfg) or not arm.tem_rotulo(ano, tipo):
            continue
        caminho = f"{prefixo}_y_{tipo}.npy"
        if not os.path.exists(caminho):
            if indices is None:
                indices = np.load(prefixo + "_indices.npy").astype(np.int64)
            np.save(caminho, arm.rotulo(ano, indices, tipo))
        saida[tipo] = np.load(caminho).astype(np.int64)
    return saida


def metricas_extras(cfg: dict, arm: atr.Armazem, ano: int, p: np.ndarray, fracao: float) -> dict:
    linha = {}
    for tipo, y in rotulos_avaliacao(cfg, arm, ano).items():
        m = metricas(y, p, fracao)
        linha.update({f"{tipo}_{k}": m[k] for k in METRICAS_EXTRAS})
    return linha


def corrigir_prior(p_amostrada: np.ndarray, beta: float) -> np.ndarray:
    beta = float(beta)
    if not beta > 0:
        raise SystemExit(f"ERRO correcao de prior: beta deve ser positivo; recebido {beta}")
    p = np.asarray(p_amostrada, dtype=np.float64)
    return np.clip(beta * p / (beta * p - p + 1.0), 0.0, 1.0)


def logito(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    return np.log(p) - np.log1p(-p)


# A calibração transforma o valor já corrigido pela amostragem. Os coeficientes a e b ajustam
# a escala com base nas previsões e observações históricas.
def aplicar_calibracao(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(float(a) + float(b) * logito(p))))


def arquivo_calibracao(cfg: dict, modelo: str, cenario: str) -> Path:
    return base.saida(cfg) / f"calibracao_{modelo}_{cenario}.json"


def ler_calibracao(cfg: dict, modelo: str, cenario: str, ano: int) -> tuple[float, float] | None:
    caminho = arquivo_calibracao(cfg, modelo, cenario)
    if not caminho.exists():
        return None
    valores = base.ler_json(caminho).get("parametros", {}).get(str(int(ano)))
    return (float(valores[0]), float(valores[1])) if valores else None


def ajustar_calibracao(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    modelo = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500).fit(np.asarray(x, dtype=np.float64)[:, None], np.asarray(y).astype(np.int64))
    return float(modelo.intercept_[0]), float(modelo.coef_[0, 0])


def calibrar(cfg: dict, arm: atr.Armazem, modelo: str, cenario: str, mon: base.Monitor) -> pd.DataFrame:
    opcoes = cfg.get("calibracao", {})
    pontos = int(opcoes.get("pontos_por_ano", 2_000_000))
    minimo = int(opcoes.get("anos_minimos", 2))
    disponiveis = {}
    for ano in cfg["anos_rolantes"]:
        caminho = arquivo_predicao_rolante(cfg, modelo, cenario, ano)
        if caminho.exists():
            _, y, meta = amostra_avaliacao(cfg, arm, ano)
            disponiveis[int(ano)] = (np.load(caminho).astype(np.float64), np.asarray(y).astype(np.int64), float(meta["fracao"]))
    anos_alvo = sorted(set(disponiveis) | set(int(a) for a in cfg["anos_finais"]) | set(base.anos_previsao(cfg)))
    parametros, linhas = {}, []
    for ano in anos_alvo:
        # Para ajustar a escala do Random Forest de um ano, compara previsões rolantes de anos
        # anteriores com as queimas observadas nesses anos. O par de coeficientes fica
        # associado ao ano-alvo.
        anteriores = [a for a in sorted(disponiveis) if a < ano]
        if len(anteriores) < minimo:
            continue
        xs, ys = [], []
        for a in anteriores:
            p, y, _ = disponiveis[a]
            escolha = np.random.default_rng([int(cfg["semente"]), a, 17]).permutation(p.size)[:pontos]
            xs.append(logito(p[escolha]))
            ys.append(y[escolha])
        a_cal, b_cal = ajustar_calibracao(np.concatenate(xs), np.concatenate(ys))
        parametros[str(ano)] = [a_cal, b_cal]
        linha = {"ano": ano, "modelo": modelo, "cenario": cenario, "anos_usados": f"{anteriores[0]}-{anteriores[-1]}", "a": a_cal, "b": b_cal}
        if ano in disponiveis:
            p, y, fracao = disponiveis[ano]
            q = aplicar_calibracao(p, a_cal, b_cal)
            linha.update({"brier_antes": float(np.mean((p - y) ** 2)), "brier_depois": float(np.mean((q - y) ** 2)), "queimadas_esperadas_antes": float(p.sum() / fracao), "queimadas_esperadas_depois": float(q.sum() / fracao), "queimadas_observadas": float(y.sum() / fracao)})
        linhas.append(linha)
        mon(f"calibracao {modelo} {cenario} {ano}: a={a_cal:.3f} b={b_cal:.3f} com {anteriores[0]}-{anteriores[-1]}")
    base.salvar_json(arquivo_calibracao(cfg, modelo, cenario), {"modelo": modelo, "cenario": cenario, "metodo": "regressao logistica do rotulo no logito da previsao dos anos anteriores (Platt temporal)", "parametros": parametros})
    tabela = pd.DataFrame(linhas)
    destino = base.saida(cfg, "tabelas") / "calibracao_30m.csv"
    if destino.exists():
        antiga = pd.read_csv(destino)
        antiga = antiga[~((antiga["modelo"] == modelo) & (antiga["cenario"] == cenario))]
        tabela = pd.concat([antiga, tabela], ignore_index=True)
    tabela.to_csv(destino, index=False)
    return tabela


# Avança pelos anos de avaliação e ajusta um modelo novo com amostras de anos anteriores a
# cada alvo. A janela usada para escolher os parâmetros é definida à parte. As métricas
# comparam as previsões com as queimas observadas no ano avaliado.
def rolante(cfg: dict, arm: atr.Armazem, modelo: str, cenario: str, mon: base.Monitor, destino: Path, parametros: dict | None = None, rotulo_parametros: str | None = None, guardar: bool = False) -> list[dict]:
    import joblib

    razao = int(cfg["razao_por_modelo"][modelo])
    colunas = colunas_do_cenario(cfg, cenario)
    feitos = anos_feitos(destino, cenario=cenario, modelo=modelo)
    linhas = []
    for ano in cfg["anos_rolantes"]:
        salvar_modelo = guardar and int(ano) in cfg["anos_finais"]
        if int(ano) in feitos and (not salvar_modelo or arquivo_modelo(cfg, modelo, cenario, ano).exists()):
            continue
        if parametros is None:
            janela = janela_do_ano(cfg, modelo, ano)
            params, rotulo = vencedor(cfg, modelo, cenario, janela), f"cv<={janela}"
        else:
            params, rotulo = dict(parametros), rotulo_parametros or "fixos"
        anos = [a for a in cfg["anos_trabalho"] if a < ano]
        X, y, beta = dados_treino(cfg, arm, anos, colunas, razao)
        inicio = time.perf_counter()
        estimador = ajustar(criar(cfg, modelo, params, colunas), X, y)
        segundos_treino = time.perf_counter() - inicio
        linhas_treino, positivos_treino = int(y.size), int(y.sum())
        del X, y
        Xa, ya, meta = dados_avaliacao(cfg, arm, ano, colunas)
        p = corrigir_prior(prever(estimador, Xa), beta)
        if guardar:
            np.save(arquivo_predicao_rolante(cfg, modelo, cenario, ano), p.astype(np.float32))
        linha = {"ano": int(ano), "cenario": cenario, "modelo": modelo, "rotulo": rotulo_treino(cfg), "razao": razao, "beta": beta, "treino": f"{anos[0]}-{anos[-1]}", "linhas_treino": linhas_treino, "queimadas_treino": positivos_treino, "parametros": rotulo, "parametros_json": json.dumps(params, sort_keys=True), **metricas(ya, p, meta["fracao"]), **metricas_extras(cfg, arm, ano, p, meta["fracao"]), "segundos_treino": round(segundos_treino, 1), "segundos": round(time.perf_counter() - inicio, 1)}
        if salvar_modelo:
            joblib.dump({"modelo": estimador, "colunas": colunas, "beta": beta, "parametros": params, "anos": anos, "razao": razao, "cenario": cenario, "nome": modelo}, arquivo_modelo(cfg, modelo, cenario, ano))
        if int(ano) not in feitos:
            anexar(destino, linha)
        linhas.append(linha)
        mon(f"rolante {cenario} {modelo} {ano}: pr_auc={linha['pr_auc']:.5f} roc={linha['roc_auc']:.4f} captura_1%={linha['captura_1%']:.3f} ({linha['segundos']:.0f} s)")
        del Xa, ya, p, estimador
    return linhas
