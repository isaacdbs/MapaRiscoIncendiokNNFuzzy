from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from . import avaliacao, r30_atributos as atr, r30_base as base, r30_treino as treino

AREAS = treino.AREAS
LIMITES_LOGITO = (-20.0, 8.0)
CAIXAS = 28000
NIVEIS = ("30m_corrigido", "30m_professor", "500m", "900m")
NIVEIS_FOGO = ("30m_fogo", "30m_fogo_media500m")
TODOS_NIVEIS = NIVEIS + NIVEIS_FOGO
ROTULOS_MAPA = ("corrigido", "professor", "fogo")
SUFIXO_SUAVE = "_suave"
AMOSTRA_DISPOSITIVO = 20000


def logito(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return np.log(p) - np.log1p(-p)


def sigmoide(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


class Histograma:
    def __init__(self, caixas: int = CAIXAS, limites: tuple[float, float] = LIMITES_LOGITO):
        self.caixas = int(caixas)
        self.lo, self.hi = (float(v) for v in limites)
        self.largura = (self.hi - self.lo) / self.caixas
        self.total = np.zeros(self.caixas, dtype=np.int64)
        self.positivos = np.zeros(self.caixas, dtype=np.int64)
        self.somas = np.zeros(3, dtype=np.float64)

    @property
    def n(self) -> int:
        return int(self.total.sum())

    def caixa(self, p) -> np.ndarray:
        z = (logito(p) - self.lo) / self.largura
        return np.clip(np.floor(z), 0, self.caixas - 1).astype(np.int64)

    def adicionar(self, p, y) -> None:
        p = np.asarray(p, dtype=np.float64)
        y = np.asarray(y).astype(bool)
        b = self.caixa(p)
        self.total += np.bincount(b, minlength=self.caixas)
        self.positivos += np.bincount(b[y], minlength=self.caixas)
        self.somas += np.array([p.sum(), np.dot(p, p), p[y].sum()])

    def juntar(self, outro: "Histograma") -> "Histograma":
        novo = Histograma(self.caixas, (self.lo, self.hi))
        novo.total = self.total + outro.total
        novo.positivos = self.positivos + outro.positivos
        novo.somas = self.somas + outro.somas
        return novo

    def metricas(self, fracao: float = 1.0) -> dict:
        t = self.total[::-1].astype(np.float64)
        q = self.positivos[::-1].astype(np.float64)
        n, P = float(t.sum()), float(q.sum())
        N = n - P
        linha = {"n": int(n), "positivos": int(P), "prevalencia": P / n if n else float("nan")}
        nomes = ["pr_auc", "roc_auc", "pr_auc_sobre_prevalencia", "brier", "queimadas_esperadas", "queimadas_observadas"] + [f"captura_{a}%" for a in AREAS]
        linha.update({k: float("nan") for k in nomes})
        if P == 0 or N == 0:
            return linha
        tp = np.cumsum(q)
        fp = np.cumsum(t - q)
        precisao = tp / np.maximum(tp + fp, 1.0)
        pr = float(np.sum(q * precisao) / P)
        roc = float(np.sum((t - q) * (tp - q / 2.0)) / (P * N))
        soma_p, soma_p2, soma_py = (float(v) for v in self.somas)
        linha.update({"pr_auc": pr, "roc_auc": roc, "pr_auc_sobre_prevalencia": pr / (P / n), "brier": (soma_p2 - 2.0 * soma_py + P) / n, "queimadas_esperadas": soma_p / fracao, "queimadas_observadas": P / fracao})
        acumulado = np.cumsum(t)
        for area in AREAS:
            k = n * area / 100.0
            b = min(int(np.searchsorted(acumulado, k)), t.size - 1)
            antes_t, antes_q = acumulado[b] - t[b], tp[b] - q[b]
            parte = (k - antes_t) / t[b] if t[b] > 0 else 0.0
            linha[f"captura_{area}%"] = float((antes_q + parte * q[b]) / P)
        return linha

    # O histograma conta quantos valores caem em cada faixa. O índice soma os pixels das
    # faixas inferiores e metade dos pixels da própria faixa, em proporção ao total. Assim,
    # valores dentro da mesma faixa recebem o mesmo percentil aproximado.
    def indice(self, p) -> np.ndarray:
        abaixo = np.cumsum(self.total) - self.total
        meio = (abaixo + 0.5 * self.total) * (100.0 / max(self.n, 1))
        return meio[self.caixa(p)].astype(np.float32)

    def quantil(self, q: float) -> float:
        alvo = float(q) * self.n
        acumulado = np.cumsum(self.total)
        b = min(int(np.searchsorted(acumulado, alvo)), self.caixas - 1)
        antes = acumulado[b] - self.total[b]
        parte = (alvo - antes) / self.total[b] if self.total[b] else 0.5
        return float(sigmoide(self.lo + self.largura * (b + min(max(parte, 0.0), 1.0))))

    def salvar(self, caminho: Path) -> None:
        np.savez(caminho, total=self.total, positivos=self.positivos, somas=self.somas, forma=np.array([self.caixas, self.lo, self.hi]))

    @classmethod
    def ler(cls, caminho: Path) -> "Histograma":
        dados = np.load(caminho)
        caixas, lo, hi = dados["forma"]
        novo = cls(int(caixas), (float(lo), float(hi)))
        novo.total = dados["total"].astype(np.int64)
        novo.positivos = dados["positivos"].astype(np.int64)
        novo.somas = dados["somas"].astype(np.float64)
        return novo


@dataclass
class Entrada:
    modelo: object
    colunas: list[str]
    beta: float | None
    descricao: dict
    suavizar: bool = False
    calibracao: tuple[float, float] | None = None


def pasta_mapas(cfg: dict) -> Path:
    return base.grande(cfg, "mapas_dados")


def arquivo_p(cfg: dict, nome: str, ano: int) -> Path:
    return pasta_mapas(cfg) / f"p_{nome}_{int(ano)}.npy"


def arquivo_resumo(cfg: dict, nome: str, ano: int) -> Path:
    return base.saida(cfg, "tabelas", "mapas") / f"avaliacao_{nome}_{int(ano)}.json"


def arquivo_histograma(cfg: dict, nome: str, ano: int, rotulo: str) -> Path:
    return pasta_mapas(cfg) / f"hist_{rotulo}_{nome}_{int(ano)}.npz"


def arquivo_agregado(cfg: dict, nome: str, ano: int) -> Path:
    return pasta_mapas(cfg) / f"agregados_{nome}_{int(ano)}.npz"


def numero_celulas_900m(cfg: dict) -> int:
    return int(pd.read_parquet(base.no_projeto(cfg["estatica_900m"]), columns=["Y"]).shape[0])


def cobertura900(cfg: dict, arm: atr.Armazem) -> np.ndarray:
    caminho = base.arquivo_armazem(cfg, "cobertura900")
    if caminho.exists():
        return np.load(caminho)
    contagem = np.zeros(numero_celulas_900m(cfg), dtype=np.int64)
    passo = int(cfg["bloco_pixels"])
    for ini in range(0, arm.n, passo):
        bloco = np.asarray(arm.idx900[ini:ini + passo], dtype=np.int64)
        contagem += np.bincount(bloco[bloco >= 0], minlength=contagem.size)
    base.salvar(cfg, "cobertura900", contagem)
    return contagem


def _rotulo_professor(positivos: np.ndarray, ini: int, fim: int) -> np.ndarray:
    y = np.zeros(fim - ini, dtype=bool)
    a, b = np.searchsorted(positivos, [ini, fim])
    y[positivos[a:b] - ini] = True
    return y


def colunas_900m(cfg: dict) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.read_schema(base.no_projeto(cfg["estatica_900m"])).names)


def metricas_agregadas(cfg: dict, arm: atr.Armazem, ano: int, s500: np.ndarray, s900: np.ndarray) -> dict:
    saida = {}
    c500 = arm.cobertura500()
    minimo = 0.5 * float(np.median(c500[c500 > 0]))
    ok = c500 >= minimo
    linha = treino.metricas(arm.queimou500[int(ano)][ok].astype(np.int64), s500[ok] / c500[ok], 1.0)
    saida["500m"] = {**linha, "cobertura_minima_pixels_30m": minimo, "pixels_500m_cobertos": int((c500 > 0).sum())}
    coluna = f"queimou_{int(ano)}"
    if coluna not in colunas_900m(cfg):
        return saida
    c900 = cobertura900(cfg, arm)
    minimo = 0.5 * float(np.median(c900[c900 > 0]))
    ok = c900 >= minimo
    rotulo = pd.read_parquet(base.no_projeto(cfg["estatica_900m"]), columns=[coluna])[coluna].to_numpy().astype(np.int64)
    linha = treino.metricas(rotulo[ok], s900[ok] / c900[ok], 1.0)
    saida["900m"] = {**linha, "cobertura_minima_pixels_30m": minimo, "celulas_900m_cobertas": int((c900 > 0).sum()), "celulas_900m_total": int(c900.size)}
    return saida


def preparar_dispositivo(cfg: dict, arm: atr.Armazem, ano: int, e: Entrada) -> str:
    opcoes = cfg["modelagem"]
    if not hasattr(e.modelo, "preparar_previsao"):
        return "cpu"
    dispositivo = str(opcoes.get("dispositivo_xgboost", "cpu")) if opcoes.get("prever_na_gpu", False) else "cpu"
    amostra = arm.matriz(ano, slice(0, min(AMOSTRA_DISPOSITIVO, arm.n)), e.colunas)
    if e.modelo.preparar_previsao(dispositivo, amostra):
        return f"{dispositivo} (floresta unificada)"
    if dispositivo != "cpu" and e.modelo.preparar_previsao("cpu", amostra):
        return "cpu (floresta unificada)"
    return "cpu (lotes)"


def sigma_clima(arm: atr.Armazem, ano: int, colunas) -> np.ndarray:
    forma = tuple(int(v) for v in arm.clima["forma"])
    lin, col = arm.clima["lin"].astype(np.int64), arm.clima["col"].astype(np.int64)
    sigmas = []
    for nome in colunas:
        chave, defasagem = atr.CLIMA[nome]
        grade = np.full(forma, np.nan)
        grade[lin, col] = arm.clima[f"{chave}_{int(ano) - defasagem}"]
        diferencas = np.concatenate([np.abs(np.diff(grade, axis=0)).ravel(), np.abs(np.diff(grade, axis=1)).ravel()])
        diferencas = diferencas[np.isfinite(diferencas)]
        sigmas.append(float(np.median(diferencas)) if diferencas.size else 0.0)
    return np.array(sigmas, dtype=np.float64)


def deslocamentos(pontos: int, dimensoes: int, semente: int) -> np.ndarray:
    from scipy.special import ndtri

    rng = np.random.default_rng([int(semente), int(pontos), int(dimensoes)])
    u = np.column_stack([(rng.permutation(int(pontos)) + rng.random(int(pontos))) / int(pontos) for _ in range(int(dimensoes))])
    z = ndtri(np.clip(u, 1e-6, 1 - 1e-6))
    return z - z.mean(axis=0)


# Primeiro o modelo estima o valor a partir dos atributos. beta corrige a proporção de queima
# usada na amostragem. Quando há coeficientes de calibração para o ano, eles ajustam a escala
# em seguida.
def _prever_entrada(e: Entrada, X: np.ndarray) -> np.ndarray:
    p = treino.prever(e.modelo, X)
    if e.beta is not None:
        p = treino.corrigir_prior(p, e.beta)
    if e.calibracao is not None:
        p = treino.aplicar_calibracao(p, *e.calibracao)
    return p


def prever_mapas(cfg: dict, arm: atr.Armazem, ano: int, entradas: dict[str, Entrada], mon: base.Monitor) -> dict[str, dict]:
    ano = int(ano)
    saidas = {}
    for nome, e in entradas.items():
        saidas[nome] = (nome, False)
        if e.suavizar and any(c in atr.CLIMA for c in e.colunas):
            saidas[nome + SUFIXO_SUAVE] = (nome, True)
    faltam = {s: v for s, v in saidas.items() if not (arquivo_resumo(cfg, s, ano).exists() and arquivo_p(cfg, s, ano).exists())}
    if faltam:
        usados = {v[0]: entradas[v[0]] for v in faltam.values()}
        colunas = []
        for e in usados.values():
            colunas.extend(c for c in e.colunas if c not in colunas)
        selecao = {nome: [colunas.index(c) for c in e.colunas] for nome, e in usados.items()}
        opcoes = cfg["mapas"].get("suavizar_clima", {})
        pontos = int(opcoes.get("pontos", 16))
        suaves = {}
        for nome, e in usados.items():
            if nome + SUFIXO_SUAVE in faltam:
                indices = [j for j, c in enumerate(e.colunas) if c in atr.CLIMA]
                sigma = sigma_clima(arm, ano, [e.colunas[j] for j in indices]) * float(opcoes.get("fator_sigma", 1.0))
                suaves[nome] = (indices, sigma, deslocamentos(pontos, len(indices), int(cfg["semente"])) * sigma)
        rotulos = [r for r in ROTULOS_MAPA if arm.tem_rotulo(ano, r)]
        for nome, e in usados.items():
            mon(f"mapa {ano}: {nome} previsto no dispositivo {preparar_dispositivo(cfg, arm, ano, e)}")
        parciais = {s: arquivo_p(cfg, s, ano).with_name(f"p_{s}_{ano}.parcial.npy") for s in faltam}
        # Reserva em disco uma posição por pixel válido. Cada bloco preenche sua fatia e
        # atualiza os contadores, de modo que a matriz de atributos de todo o Acre não precisa
        # caber na memória.
        destinos = {s: open_memmap(parciais[s], mode="w+", dtype=np.float32, shape=(arm.n,)) for s in faltam}
        histogramas = {s: {r: Histograma() for r in ROTULOS_MAPA} for s in faltam}
        n500 = arm.forma500[0] * arm.forma500[1]
        n900 = int(cobertura900(cfg, arm).size)
        s500 = {s: np.zeros(n500, dtype=np.float64) for s in faltam}
        s900 = {s: np.zeros(n900, dtype=np.float64) for s in faltam}
        positivos = {r: np.sort(arm.positivos(ano, r)) for r in ("professor", "fogo") if r in rotulos}
        passo = int(cfg["bloco_pixels"])
        for ini in range(0, arm.n, passo):
            fim = min(ini + passo, arm.n)
            fatia = slice(ini, fim)
            X = arm.matriz(ano, fatia, colunas)
            ys = {"corrigido": arm.rotulo(ano, fatia).astype(bool) if "corrigido" in rotulos else np.zeros(fim - ini, dtype=bool)}
            for r, lista in positivos.items():
                ys[r] = _rotulo_professor(lista, ini, fim)
            i5 = np.asarray(arm.idx500[fatia], dtype=np.int64)
            i9 = np.asarray(arm.idx900[fatia], dtype=np.int64)
            ok9 = i9 >= 0
            for nome, e in usados.items():
                j = selecao[nome]
                Xm = X if j == list(range(len(colunas))) else X[:, j]
                calculadas = {}
                if nome in faltam:
                    calculadas[nome] = _prever_entrada(e, Xm)
                if nome in suaves:
                    indices, _, passos = suaves[nome]
                    Xs = np.array(Xm, dtype=np.float32, copy=True)
                    originais = Xs[:, indices].copy()
                    soma = np.zeros(Xs.shape[0], dtype=np.float64)
                    for deslocamento in passos:
                        Xs[:, indices] = originais + deslocamento.astype(np.float32)
                        soma += _prever_entrada(e, Xs)
                    calculadas[nome + SUFIXO_SUAVE] = soma / len(passos)
                    del Xs, originais, soma
                for s, p in calculadas.items():
                    destinos[s][ini:fim] = p
                    for r, y in ys.items():
                        histogramas[s][r].adicionar(p, y)
                    s500[s] += np.bincount(i5, weights=p, minlength=n500)
                    s900[s] += np.bincount(i9[ok9], weights=p[ok9], minlength=n900)
                del Xm, calculadas
            del X
            mon(f"mapa {ano}: {fim} de {arm.n} pixels ({', '.join(faltam)})")
        medias = {}
        if "fogo" in rotulos:
            c500 = arm.cobertura500()
            medias = {s: Histograma() for s in faltam}
            for ini in range(0, arm.n, passo):
                fim = min(ini + passo, arm.n)
                i5 = np.asarray(arm.idx500[ini:fim], dtype=np.int64)
                y = _rotulo_professor(positivos["fogo"], ini, fim)
                for s in faltam:
                    medias[s].adicionar(s500[s][i5] / np.maximum(c500[i5], 1), y)
            mon(f"mapa {ano}: previsao media de 500 m contra o rotulo de 30 m do MapBiomas Fogo")
        for s, (nome, suave) in faltam.items():
            e = entradas[nome]
            destinos[s].flush()
            del destinos[s]
            parciais[s].replace(arquivo_p(cfg, s, ano))
            hs = histogramas[s]
            hs["corrigido"].salvar(arquivo_histograma(cfg, s, ano, "corrigido"))
            for r in rotulos:
                if r != "corrigido":
                    hs[r].salvar(arquivo_histograma(cfg, s, ano, r))
            np.savez(arquivo_agregado(cfg, s, ano), s500=s500[s], s900=s900[s])
            extra = {"suavizado_no_clima": suave}
            if suave:
                indices, sigma, _ = suaves[nome]
                extra.update({"clima_suavizado": [e.colunas[j] for j in indices], "sigma_clima": [float(v) for v in sigma], "pontos_suavizacao": pontos})
            resumo = {"nome": s, "ano": ano, **e.descricao, "beta": e.beta, "calibracao": list(e.calibracao) if e.calibracao is not None else None, "colunas": e.colunas, **extra, "rotulos": rotulos}
            if "corrigido" in rotulos:
                resumo["30m_corrigido"] = hs["corrigido"].metricas()
                resumo.update(metricas_agregadas(cfg, arm, ano, s500[s], s900[s]))
            if "professor" in rotulos:
                resumo["30m_professor"] = hs["professor"].metricas()
            if "fogo" in rotulos:
                resumo["30m_fogo"] = hs["fogo"].metricas()
                resumo["30m_fogo_media500m"] = medias[s].metricas()
            base.salvar_json(arquivo_resumo(cfg, s, ano), resumo)
            notas = ", ".join(f"{nivel}={resumo[nivel]['pr_auc']:.5f}" for nivel in TODOS_NIVEIS if nivel in resumo)
            mon(f"mapa {s} {ano}: pr_auc {notas or 'sem rotulo'}")
    return {s: base.ler_json(arquivo_resumo(cfg, s, ano)) for s in saidas}


def tabela_resumos(cfg: dict) -> pd.DataFrame:
    linhas = []
    for caminho in sorted(base.saida(cfg, "tabelas", "mapas").glob("avaliacao_*.json")):
        resumo = base.ler_json(caminho)
        comuns = {k: v for k, v in resumo.items() if not isinstance(v, (dict, list))}
        for nivel in TODOS_NIVEIS:
            if nivel in resumo:
                linhas.append({**comuns, "nivel": nivel, **resumo[nivel]})
    return pd.DataFrame(linhas)
