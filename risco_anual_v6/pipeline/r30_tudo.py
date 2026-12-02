from __future__ import annotations

import gc
import os
import shutil
import time

import numpy as np
import psutil
import xgboost

from . import modelos, r30_atributos as atr, r30_base as base

THREADS = int(os.cpu_count() or 16)
MODOS = ("ponderado", "memoria_externa")


def _tipos(colunas) -> list[str]:
    return ["c" if c == modelos.COLUNA_VEG else "q" for c in colunas]


class Iterador(xgboost.DataIter):
    def __init__(self, arm: atr.Armazem, anos, colunas, bloco: int, prefixo: str, no_host: bool, mon: base.Monitor, limite: int | None = None):
        self.arm = arm
        self.colunas = list(colunas)
        self.tipos = _tipos(self.colunas)
        fim = arm.n if limite is None else min(arm.n, int(limite))
        self.partes = [(int(a), i, min(i + int(bloco), fim)) for a in anos for i in range(0, fim, int(bloco))]
        self.mon = mon
        self.i = 0
        self.positivos = 0
        self.linhas = 0
        self.passadas = 0
        super().__init__(cache_prefix=prefixo, on_host=no_host)

    def next(self, input_data) -> bool:
        if self.i >= len(self.partes):
            return False
        ano, ini, fim = self.partes[self.i]
        X = self.arm.matriz(ano, slice(ini, fim), self.colunas)
        y = self.arm.rotulo(ano, slice(ini, fim))
        if self.passadas == 0:
            self.positivos += int(y.sum())
            self.linhas += int(y.size)
        input_data(data=X, label=y, feature_names=self.colunas, feature_types=self.tipos)
        self.i += 1
        if self.i % 4 == 0 or self.i == len(self.partes):
            self.mon(f"memoria externa, passada {self.passadas + 1}: bloco {self.i} de {len(self.partes)}")
        return True

    def reset(self) -> None:
        if self.i > 0:
            self.passadas += 1
        self.i = 0


class IteradorPonderado(xgboost.DataIter):
    def __init__(self, arm: atr.Armazem, lotes: list[tuple[int, np.ndarray]], colunas, peso_negativo: float, mon: base.Monitor):
        self.arm = arm
        self.lotes = lotes
        self.colunas = list(colunas)
        self.tipos = _tipos(self.colunas)
        self.peso = np.float32(peso_negativo)
        self.mon = mon
        self.i = 0
        self.positivos = 0
        self.linhas = 0
        self.passadas = 0
        super().__init__(release_data=True)

    def next(self, input_data) -> bool:
        if self.i >= len(self.lotes):
            return False
        ano, indices = self.lotes[self.i]
        X = self.arm.matriz(ano, indices, self.colunas)
        y = self.arm.rotulo(ano, indices)
        if self.passadas == 0:
            self.positivos += int(y.sum())
            self.linhas += int(y.size)
        peso = np.where(y == 1, np.float32(1.0), self.peso).astype(np.float32)
        input_data(data=X, label=y, weight=peso, feature_names=self.colunas, feature_types=self.tipos)
        self.i += 1
        if self.i % 4 == 0 or self.i == len(self.lotes):
            self.mon(f"todos os pixels ponderados, passada {self.passadas + 1}: lote {self.i} de {len(self.lotes)}")
        return True

    def reset(self) -> None:
        if self.i > 0:
            self.passadas += 1
        self.i = 0


class Progresso(xgboost.callback.TrainingCallback):
    def __init__(self, mon: base.Monitor, total: int):
        self.mon = mon
        self.total = int(total)
        self.inicio = time.perf_counter()
        super().__init__()

    def after_iteration(self, model, epoch, evals_log) -> bool:
        feitas = epoch + 1
        if feitas % 10 == 0 or feitas == self.total or feitas <= 2:
            decorrido = time.perf_counter() - self.inicio
            self.mon(f"rodada {feitas} de {self.total} ({decorrido / feitas:.1f} s por rodada)")
        return False


def parametros_xgb(cfg: dict, parametros: dict, colunas, dispositivo: str) -> tuple[dict, int]:
    resto = dict(parametros)
    monotonia = bool(resto.pop(modelos.MONOTONIA, False))
    rodadas = int(resto.pop("n_estimators", 400))
    nomes = {"learning_rate": "eta", "reg_lambda": "lambda"}
    saida = {"objective": "binary:logistic", "tree_method": "hist", "device": dispositivo, "eval_metric": "logloss", "seed": int(cfg["semente"]), "nthread": THREADS, "max_bin": int(cfg["tudo"]["max_bin"])}
    for chave, valor in resto.items():
        saida[nomes.get(chave, chave)] = valor
    if monotonia:
        saida["monotone_constraints"] = "(" + ",".join(str(v) for v in modelos.restricoes_monotonicas(list(colunas), True)) + ")"
    return saida, rodadas


def _privada() -> float:
    info = psutil.Process().memory_info()
    return float(getattr(info, "private", info.rss))


def _treinar_booster(params: dict, matriz, total: int, mon: base.Monitor) -> tuple[xgboost.Booster, str, str | None]:
    try:
        return xgboost.train(params, matriz, num_boost_round=total, callbacks=[Progresso(mon, total)]), params["device"], None
    except xgboost.core.XGBoostError as erro:
        if params["device"] == "cpu":
            raise
        texto = str(erro).splitlines()[0][:300]
        mon(f"AVISO treino em {params['device']} falhou ({texto}); refazendo na CPU")
        gc.collect()
        return xgboost.train({**params, "device": "cpu"}, matriz, num_boost_round=total, callbacks=[Progresso(mon, total)]), "cpu", texto


def selecao(cfg: dict, arm: atr.Armazem, ano: int, fracao: float) -> np.ndarray:
    caminho = base.grande(cfg, "tudo", "selecao") / f"selecao_{int(ano)}_{float(fracao):g}.npy"
    if caminho.exists():
        return np.load(caminho)
    rng = np.random.default_rng([int(cfg["semente"]), int(ano), 77])
    partes, passo = [], 20_000_000
    for ini in range(0, arm.n, passo):
        partes.append(np.flatnonzero(rng.random(min(passo, arm.n - ini)) < float(fracao)) + ini)
    indices = np.union1d(np.concatenate(partes), arm.positivos(ano)).astype(np.int32)
    temporario = caminho.with_name(caminho.stem + ".parcial.npy")
    np.save(temporario, indices)
    temporario.replace(caminho)
    return indices


def _salvar(cfg: dict, nome: str, booster: xgboost.Booster, meta: dict) -> None:
    pasta = base.grande(cfg, "tudo", nome)
    booster.save_model(pasta / "modelo.ubj")
    base.salvar_json(pasta / "meta.json", meta)


def treinar_ponderado(cfg: dict, arm: atr.Armazem, anos, colunas, parametros: dict, nome: str, mon: base.Monitor, rodadas: int | None = None, salvar: bool = True) -> tuple[xgboost.Booster, dict]:
    fracao = float(cfg["tudo"]["fracao_negativos"])
    if not 0 < fracao <= 1:
        raise SystemExit(f"ERRO tudo.fracao_negativos deve estar em (0, 1]; recebido {fracao}")
    lote = int(cfg["tudo"]["linhas_por_lote"])
    lotes = []
    for ano in anos:
        indices = selecao(cfg, arm, ano, fracao)
        lotes.extend((int(ano), indices[i:i + lote]) for i in range(0, indices.size, lote))
    mon(f"{len(lotes)} lotes com todas as queimadas e {100 * fracao:g}% dos pixels sem queimada de {list(anos)} (peso {1 / fracao:g})")
    iterador = IteradorPonderado(arm, lotes, colunas, 1.0 / fracao, mon)
    antes = _privada()
    inicio = time.perf_counter()
    matriz = xgboost.QuantileDMatrix(iterador, max_bin=int(cfg["tudo"]["max_bin"]), enable_categorical=True, nthread=THREADS)
    segundos_matriz = time.perf_counter() - inicio
    lotes.clear()
    iterador.lotes = []
    gc.collect()
    mon(f"matriz pronta: {matriz.num_row()} linhas, {iterador.positivos} queimadas ({segundos_matriz:.0f} s)")
    params, total = parametros_xgb(cfg, parametros, colunas, cfg["tudo"]["dispositivo"])
    total = int(rodadas) if rodadas else total
    inicio = time.perf_counter()
    booster, dispositivo, erro = _treinar_booster(params, matriz, total, mon)
    segundos_treino = time.perf_counter() - inicio
    negativos = iterador.linhas - iterador.positivos
    meta = {"nome": nome, "modo": "ponderado", "anos": [int(a) for a in anos], "colunas": list(colunas), "parametros": parametros, "params_xgboost": {**params, "device": dispositivo}, "dispositivo": dispositivo, "erro_gpu": erro, "rodadas": total, "linhas": int(matriz.num_row()), "queimadas": int(iterador.positivos), "sem_queimada_usados": int(negativos), "pixels_representados": int(arm.n * len(list(anos))), "fracao_negativos": fracao, "peso_negativo": 1 / fracao, "segundos_matriz": round(segundos_matriz, 1), "segundos_treino": round(segundos_treino, 1), "segundos_por_rodada": round(segundos_treino / total, 3), "memoria_privada_gb": round((_privada() - antes) / 2**30, 2), "memoria_pico_gb": round(max(mon.maximo - antes, 0.0) / 2**30, 2), "maximo_amostrado_gb": round(mon.maximo / 2**30, 2)}
    del matriz
    gc.collect()
    if salvar:
        _salvar(cfg, nome, booster, meta)
    return booster, meta


def treinar_memoria_externa(cfg: dict, arm: atr.Armazem, anos, colunas, parametros: dict, nome: str, mon: base.Monitor, rodadas: int | None = None, salvar: bool = True, limite: int | None = None) -> tuple[xgboost.Booster, dict]:
    cache = base.grande(cfg, "tudo", nome, "cache")
    no_host = bool(cfg["tudo"]["cache_no_host"])
    iterador = Iterador(arm, anos, colunas, int(cfg["tudo"]["bloco_pixels"]), str(cache / "xgb"), no_host, mon, limite)
    antes = _privada()
    inicio = time.perf_counter()
    matriz = xgboost.ExtMemQuantileDMatrix(iterador, max_bin=int(cfg["tudo"]["max_bin"]), enable_categorical=True, nthread=THREADS)
    segundos_matriz = time.perf_counter() - inicio
    tamanho_cache = sum(f.stat().st_size for f in cache.glob("*") if f.is_file())
    mon(f"matriz de memoria externa pronta: {matriz.num_row()} linhas, {iterador.positivos} queimadas, cache {tamanho_cache / 2**30:.1f} GB ({segundos_matriz:.0f} s)")
    params, total = parametros_xgb(cfg, parametros, colunas, "cpu")
    total = int(rodadas) if rodadas else total
    inicio = time.perf_counter()
    booster = xgboost.train(params, matriz, num_boost_round=total, callbacks=[Progresso(mon, total)])
    segundos_treino = time.perf_counter() - inicio
    meta = {"nome": nome, "modo": "memoria_externa", "anos": [int(a) for a in anos], "colunas": list(colunas), "parametros": parametros, "params_xgboost": params, "dispositivo": "cpu", "rodadas": total, "linhas": int(matriz.num_row()), "queimadas": int(iterador.positivos), "segundos_matriz": round(segundos_matriz, 1), "segundos_treino": round(segundos_treino, 1), "segundos_por_rodada": round(segundos_treino / total, 3), "cache_gb": round(tamanho_cache / 2**30, 2), "memoria_privada_gb": round((_privada() - antes) / 2**30, 2), "memoria_pico_gb": round(max(mon.maximo - antes, 0.0) / 2**30, 2), "maximo_amostrado_gb": round(mon.maximo / 2**30, 2)}
    del matriz, iterador
    gc.collect()
    shutil.rmtree(cache, ignore_errors=True)
    if salvar:
        _salvar(cfg, nome, booster, meta)
    return booster, meta


def treinar(cfg: dict, arm: atr.Armazem, anos, colunas, parametros: dict, nome: str, mon: base.Monitor, rodadas: int | None = None) -> tuple[xgboost.Booster, dict]:
    modo = cfg["tudo"]["modo"]
    if modo not in MODOS:
        raise SystemExit(f"ERRO tudo.modo {modo!r}; validos: {MODOS}")
    funcao = treinar_ponderado if modo == "ponderado" else treinar_memoria_externa
    return funcao(cfg, arm, anos, colunas, parametros, nome, mon, rodadas)


def existe(cfg: dict, nome: str) -> bool:
    pasta = base.grande(cfg, "tudo", nome)
    return (pasta / "modelo.ubj").exists() and (pasta / "meta.json").exists()


def carregar(cfg: dict, nome: str) -> tuple[xgboost.Booster, dict]:
    pasta = base.grande(cfg, "tudo", nome)
    booster = xgboost.Booster()
    booster.load_model(pasta / "modelo.ubj")
    return booster, base.ler_json(pasta / "meta.json")


class Prevedor:
    def __init__(self, booster: xgboost.Booster):
        self.booster = booster
        self.booster.set_param({"device": "cpu", "nthread": THREADS})

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.asarray(self.booster.inplace_predict(np.ascontiguousarray(X, dtype=np.float32)), dtype=np.float64)
        return np.column_stack([1 - p, p])


def benchmark(cfg: dict, arm: atr.Armazem, colunas, parametros: dict, mon: base.Monitor) -> dict:
    ano = int(cfg["tudo"].get("ano_benchmark", cfg["anos_trabalho"][-3]))
    rodadas = int(cfg["tudo"]["rodadas_benchmark"])
    limite = min(arm.n, int(cfg["tudo"].get("pixels_benchmark", arm.n)))
    saida = {"ano": ano, "pixels_por_ano": arm.n, "pixels_memoria_externa": limite, "rodadas": rodadas, "colunas": list(colunas)}
    for modo in MODOS:
        mon.maximo = 0.0
        try:
            if modo == "memoria_externa":
                _, meta = treinar_memoria_externa(cfg, arm, [ano], colunas, parametros, f"benchmark_{modo}", mon, rodadas, salvar=False, limite=limite)
            else:
                _, meta = treinar_ponderado(cfg, arm, [ano], colunas, parametros, f"benchmark_{modo}", mon, rodadas, salvar=False)
            saida[modo] = meta
        except (xgboost.core.XGBoostError, MemoryError, OSError, SystemExit) as erro:
            saida[modo] = {"erro": str(erro).splitlines()[0][:500]}
        gc.collect()
        mon(f"benchmark {modo}: {saida[modo]}")
    rodadas_finais = int(parametros.get("n_estimators", 400))
    estimativas = []
    for anos_treino in (len([a for a in cfg["anos_trabalho"] if a < f]) for f in cfg["anos_finais"]):
        linha = {"anos_de_treino": anos_treino, "rodadas": rodadas_finais, "linhas_todos_os_pixels": arm.n * anos_treino}
        for modo in MODOS:
            meta = saida.get(modo, {})
            if "segundos_por_rodada" in meta:
                escala = arm.n * anos_treino / (limite if modo == "memoria_externa" else arm.n)
                linha[f"{modo}_horas"] = round((meta["segundos_matriz"] + meta["segundos_por_rodada"] * rodadas_finais) * escala / 3600, 2)
                linha[f"{modo}_memoria_gb"] = round(max(meta["memoria_pico_gb"], meta["memoria_privada_gb"]) * escala, 1)
        estimativas.append(linha)
    saida["estimativas_lineares"] = estimativas
    saida["memoria_total_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    base.salvar_json(base.saida(cfg, "tabelas") / "benchmark_tudo.json", saida)
    return saida
