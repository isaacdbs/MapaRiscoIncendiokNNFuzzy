from __future__ import annotations

import numpy as np

from . import interpolacao, r30_base as base

POR_ANO_MAPBIOMAS = {"veg": "mb", "dist_agua": "agua", "frac_agropecuaria_1km": "agro"}
POR_ANO = {"desmatamento_recente": "desmat", "frac_desmatamento_1km": "fdesm"}
ESTATICAS = {"dist_estrada": "estrada", "altitude": "altitude"}
CLIMA = {"ur_media_ano": ("ur_ano", 1), "prec_acum_ano": ("prec_ano", 1), "ur_media_pre": ("ur_pre", 0), "prec_acum_pre": ("prec_pre", 0)}
HISTORICO = {"anos_desde_ultima_queima": "anos_desde", "historico_decaido": "decaido", "queimou_ano_anterior": "anterior", "historico_entorno": "entorno"}
HISTORICO_30 = {"anos_desde_fogo30": "h30_desde", "historico_fogo30": "h30_dec", "queimou_ano_anterior_fogo30": "h30_ant", "entorno_fogo30": "h30_ent"}
PERCENTUAIS = {"frac_agropecuaria_1km", "frac_desmatamento_1km"}
TIPOS_ROTULO = ("corrigido", "professor", "fogo")


def marcar(positivos: np.ndarray, indices) -> np.ndarray:
    positivos = np.asarray(positivos, dtype=np.int64)
    if isinstance(indices, slice):
        y = np.zeros(indices.stop - indices.start, dtype=bool)
        a, b = np.searchsorted(positivos, [indices.start, indices.stop])
        y[positivos[a:b] - indices.start] = True
        return y
    return np.isin(np.asarray(indices, dtype=np.int64), positivos)


def vizinho_valido_em_blocos(lon: np.ndarray, lat: np.ndarray, transform, mascara: np.ndarray, passo: int = 20000) -> np.ndarray:
    a, _, c, _, e, f = (float(v) for v in transform[:6])
    mascara = np.asarray(mascara, dtype=bool)
    n_lin, n_col = mascara.shape
    col = np.clip(np.floor((np.asarray(lon, dtype=np.float64) - c) / a).astype(np.int64), 0, n_col - 1)
    lin = np.clip(np.floor((np.asarray(lat, dtype=np.float64) - f) / e).astype(np.int64), 0, n_lin - 1)
    ids = interpolacao.mapa_de_ids(mascara)
    saida = ids[lin, col]
    invalido = np.flatnonzero(saida < 0)
    if invalido.size:
        vl, vc = np.nonzero(mascara)
        for ini in range(0, invalido.size, int(passo)):
            sel = invalido[ini:ini + int(passo)]
            d2 = (vl[None, :] - lin[sel, None]) ** 2 + (vc[None, :] - col[sel, None]) ** 2
            melhor = d2.argmin(axis=1)
            saida[sel] = ids[vl[melhor], vc[melhor]]
    return saida


def pesos_clima(lon: np.ndarray, lat: np.ndarray, transform, mascara: np.ndarray) -> interpolacao.PesosBilineares:
    return interpolacao.pesos_bilineares(lon, lat, transform, mascara, reserva_ids=vizinho_valido_em_blocos(lon, lat, transform, mascara))


def todas_as_colunas(cfg: dict) -> list[str]:
    vistas = []
    for grupo in cfg["grupos"].values():
        for coluna in grupo:
            if coluna not in vistas:
                vistas.append(coluna)
    return vistas


# Faz a ligação entre os arquivos do preparo e os modelos. O mesmo índice compacto identifica
# um pixel na matriz de atributos e no vetor de rótulos.
class Armazem:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.grade = base.ler_grade(cfg)
        self.posicoes = base.abrir(cfg, "posicoes")
        self.n = int(self.posicoes.size)
        self.idx500 = base.abrir(cfg, "idx500")
        self.idx900 = base.abrir(cfg, "idx900")
        clima = np.load(base.arquivo_armazem(cfg, "clima.npz"))
        self.clima = {k: clima[k] for k in clima.files}
        self.transform_clima = tuple(float(v) for v in self.clima["transform"])
        self.mascara_clima = interpolacao.mascara_do_clima(tuple(int(v) for v in self.clima["forma"]), self.clima["lin"], self.clima["col"])
        rotulos = np.load(base.arquivo_armazem(cfg, "queimou_500m.npz"))
        self.anos_cicatriz = [int(a) for a in rotulos["anos"]]
        self.queimou500 = {a: rotulos["pilha"][i] for i, a in enumerate(self.anos_cicatriz)}
        self.forma500 = tuple(int(v) for v in rotulos["forma"])
        self.transform500 = tuple(float(v) for v in rotulos["transform"])
        self._cache = {}

    def cobertura500(self) -> np.ndarray:
        if "cobertura500" not in self._cache:
            contagem = np.zeros(self.forma500[0] * self.forma500[1], dtype=np.int64)
            passo = int(self.cfg["bloco_pixels"])
            for ini in range(0, self.n, passo):
                contagem += np.bincount(np.asarray(self.idx500[ini:ini + passo], dtype=np.int64), minlength=contagem.size)
            self._cache["cobertura500"] = contagem
        return self._cache["cobertura500"]

    def coluna(self, nome: str) -> np.ndarray:
        if nome not in self._cache:
            self._cache[nome] = base.abrir(self.cfg, nome)
        return self._cache[nome]

    def historico(self, ano: int) -> dict:
        chave = f"historico_{int(ano)}"
        if chave not in self._cache:
            dados = np.load(base.arquivo_armazem(self.cfg, chave + ".npz"))
            self._cache[chave] = {k: dados[k] for k in dados.files}
        return self._cache[chave]

    def _vetor(self, indices) -> np.ndarray:
        if isinstance(indices, slice):
            return np.arange(indices.start, indices.stop, dtype=np.int64)
        return np.asarray(indices, dtype=np.int64)

    def _clima(self, ano: int, indices, nomes: list[str]) -> dict[str, np.ndarray]:
        vetor = self._vetor(indices)
        saida = {nome: np.empty(vetor.size, dtype=np.float32) for nome in nomes}
        passo = int(self.cfg["bloco_clima"])
        for ini in range(0, vetor.size, passo):
            sub = vetor[ini:ini + passo]
            lon, lat = self.grade.lonlat(self.posicoes[sub])
            pesos = pesos_clima(lon, lat, self.transform_clima, self.mascara_clima)
            for nome in nomes:
                chave, defasagem = CLIMA[nome]
                saida[nome][ini:ini + sub.size] = interpolacao.interpolar(pesos, self.clima[f"{chave}_{int(ano) - defasagem}"])
        return saida

    # Cada linha representa um pixel pedido e as colunas seguem a ordem indicada pelo cenário.
    # Para prever 2026, por exemplo, os atributos derivados dos mapas anuais de cobertura usam
    # por padrão o mapa de 2025.
    def matriz(self, ano: int, indices, colunas, defasagem_mb: int = 1) -> np.ndarray:
        ano = int(ano)
        tamanho = (indices.stop - indices.start) if isinstance(indices, slice) else int(np.asarray(indices).size)
        X = np.empty((tamanho, len(colunas)), dtype=np.float32)
        climaticas = [c for c in colunas if c in CLIMA]
        clima = self._clima(ano, indices, climaticas) if climaticas else {}
        hist = None
        for j, nome in enumerate(colunas):
            if nome in POR_ANO_MAPBIOMAS:
                valores = self.coluna(f"{POR_ANO_MAPBIOMAS[nome]}_{ano - int(defasagem_mb)}")[indices]
                X[:, j] = valores / np.float32(100.0) if nome in PERCENTUAIS else valores
            elif nome in POR_ANO:
                valores = self.coluna(f"{POR_ANO[nome]}_{ano}")[indices]
                X[:, j] = valores / np.float32(100.0) if nome in PERCENTUAIS else valores
            elif nome in ESTATICAS:
                X[:, j] = self.coluna(ESTATICAS[nome])[indices]
            elif nome in HISTORICO:
                if hist is None:
                    hist = np.asarray(self.idx500[indices], dtype=np.int64)
                X[:, j] = self.historico(ano)[HISTORICO[nome]][hist]
            elif nome in HISTORICO_30:
                X[:, j] = self.coluna(f"{HISTORICO_30[nome]}_{ano}")[indices]
            elif nome in CLIMA:
                X[:, j] = clima[nome]
            else:
                raise SystemExit(f"ERRO coluna desconhecida no armazem de 30 m: {nome}")
        return X

    # O rótulo responde se o pixel queimou no ano consultado segundo a fonte escolhida. Ele
    # fornece a resposta usada no treino e na avaliação.
    def rotulo(self, ano: int, indices, tipo: str = "corrigido") -> np.ndarray:
        if tipo == "corrigido":
            return self.queimou500[int(ano)][np.asarray(self.idx500[indices], dtype=np.int64)].astype(np.uint8)
        if tipo in ("professor", "fogo"):
            return marcar(self.positivos(ano, tipo), indices).astype(np.uint8)
        raise SystemExit(f"ERRO tipo de rotulo {tipo!r}; validos: {TIPOS_ROTULO}")

    def positivos(self, ano: int, tipo: str = "corrigido") -> np.ndarray:
        if tipo not in TIPOS_ROTULO:
            raise SystemExit(f"ERRO tipo de rotulo {tipo!r}; validos: {TIPOS_ROTULO}")
        return np.asarray(self.coluna(f"positivos_{tipo}_{int(ano)}"), dtype=np.int64)

    def tem_rotulo(self, ano: int, tipo: str = "corrigido") -> bool:
        if tipo == "corrigido":
            return int(ano) in self.queimou500
        return base.existe(self.cfg, f"positivos_{tipo}_{int(ano)}")
