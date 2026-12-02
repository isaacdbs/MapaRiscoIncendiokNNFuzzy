from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

RAIZ = Path(__file__).resolve().parents[1]
OBRIGATORIAS = (
    "pasta_professor", "arquivos", "cicatriz_500m", "clima_diario", "clima_anual", "grade_900m", "predicoes_900m",
    "estatica_900m", "anos_mapbiomas", "anos_trabalho", "grupos", "cenarios", "modelos", "espacos", "razao_por_modelo",
    "semente", "saida", "saida_grande", "limite_memoria_gb", "modelagem", "bloco_pixels", "raio_entorno_pixels",
    "janela_historico_500m", "historico", "pre_temporada", "classe_floresta", "classes_desmatamento",
    "classe_agropecuaria", "fracao_avaliacao", "anos_rolantes", "anos_finais", "protocolo", "mapas", "cv", "tudo",
    "bloco_clima", "janela_cv", "modelo_principal", "parametros_cenarios",
)


# O --config do roteiro seleciona config_risco_30m_v6.json. A função resolve um caminho
# relativo a partir da pasta acima de pipeline, confere as chaves obrigatórias e verifica os
# grupos de atributos de cada cenário.
def carregar_config(caminho: str | Path | None = None) -> dict:
    caminho = Path(caminho) if caminho else RAIZ / "config_risco_30m.json"
    if not caminho.is_absolute():
        caminho = RAIZ / caminho
    cfg = json.loads(caminho.read_text(encoding="utf-8"))
    faltam = [c for c in OBRIGATORIAS if c not in cfg]
    if faltam:
        raise SystemExit(f"ERRO {caminho.name}: faltam as chaves {faltam}")
    for cenario, grupos in cfg["cenarios"].items():
        fora = [g for g in grupos if g not in cfg["grupos"]]
        if fora:
            raise SystemExit(f"ERRO {caminho.name}: cenario {cenario} usa grupos inexistentes {fora}")
    cfg["_arquivo"] = str(caminho)
    return cfg


def no_projeto(relativo: str | Path) -> Path:
    caminho = Path(relativo)
    return caminho if caminho.is_absolute() else RAIZ / caminho


def professor(cfg: dict, chave: str, ano: int | None = None) -> Path:
    relativo = cfg["arquivos"][chave]
    if ano is not None:
        relativo = relativo.format(ano=int(ano))
    return no_projeto(cfg["pasta_professor"]) / relativo


def grande(cfg: dict, *partes: str) -> Path:
    caminho = Path(cfg["saida_grande"]).joinpath(*partes)
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def saida(cfg: dict, *partes: str) -> Path:
    caminho = no_projeto(cfg["saida"]).joinpath(*partes)
    caminho.mkdir(parents=True, exist_ok=True)
    return caminho


def pasta_armazem(cfg: dict) -> Path:
    if cfg.get("pasta_armazem"):
        caminho = Path(cfg["pasta_armazem"])
        caminho.mkdir(parents=True, exist_ok=True)
        return caminho
    return grande(cfg, "armazem")


def arquivo_armazem(cfg: dict, nome: str) -> Path:
    final = nome if nome.endswith((".npy", ".npz", ".json")) else nome + ".npy"
    return pasta_armazem(cfg) / final


def anos_previsao(cfg: dict) -> list[int]:
    return sorted(int(a) for a in cfg.get("anos_previsao", []))


def anos_com_atributos(cfg: dict) -> list[int]:
    return sorted(set(int(a) for a in cfg["anos_trabalho"]) | set(anos_previsao(cfg)))


def existe(cfg: dict, nome: str) -> bool:
    return arquivo_armazem(cfg, nome).exists()


def salvar(cfg: dict, nome: str, valores: np.ndarray) -> None:
    destino = arquivo_armazem(cfg, nome)
    temporario = destino.with_name(destino.stem + ".parcial.npy")
    np.save(temporario, np.ascontiguousarray(valores))
    temporario.replace(destino)


def salvar_npz(cfg: dict, nome: str, **valores: np.ndarray) -> None:
    destino = arquivo_armazem(cfg, nome)
    temporario = destino.with_name(destino.stem + ".parcial.npz")
    np.savez(temporario, **valores)
    temporario.replace(destino)


# Por padrão, o NumPy mapeia o arquivo em disco para que cada etapa possa ler apenas as
# posições de que precisa.
def abrir(cfg: dict, nome: str, memoria: bool = True) -> np.ndarray:
    return np.load(arquivo_armazem(cfg, nome), mmap_mode="r" if memoria else None)


def salvar_json(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(dados, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def ler_json(caminho: Path) -> dict:
    return json.loads(Path(caminho).read_text(encoding="utf-8"))


def liberar_processador() -> bool:
    import sys

    if sys.platform != "win32":
        return False
    import ctypes
    import ctypes.wintypes as w

    class Estado(ctypes.Structure):
        _fields_ = [("Version", w.ULONG), ("ControlMask", w.ULONG), ("StateMask", w.ULONG)]

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = w.HANDLE
        kernel.SetProcessInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        kernel.SetProcessInformation.restype = w.BOOL
        estado = Estado(1, 0x1 | 0x4, 0)
        return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(estado), ctypes.sizeof(estado)))
    except (OSError, AttributeError, ctypes.ArgumentError):
        return False


def manter_acordado() -> bool:
    import sys

    if sys.platform != "win32":
        return False
    import ctypes

    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
        kernel.SetThreadExecutionState.restype = ctypes.c_uint32
        return kernel.SetThreadExecutionState(0x80000000 | 0x00000001) != 0
    except (OSError, AttributeError):
        return False


class Monitor:
    def __init__(self, cfg: dict, etapa: str):
        self.limite = float(cfg["limite_memoria_gb"]) * 2**30
        self.processo = psutil.Process()
        self.etapa = etapa
        self.inicio = time.perf_counter()
        self.pico = 0.0
        self.maximo = 0.0

    def __call__(self, mensagem: str = "") -> float:
        info = self.processo.memory_info()
        atual = float(getattr(info, "private", info.rss))
        self.maximo = max(self.maximo, atual)
        self.pico = max(self.pico, atual, float(getattr(info, "peak_pagefile", 0)))
        print(f"[{time.strftime('%H:%M:%S')}] {self.etapa}: {mensagem} | {atual / 2**30:.1f} GB | {time.perf_counter() - self.inicio:.0f} s", flush=True)
        if atual > self.limite:
            raise SystemExit(f"ERRO memoria em {self.etapa}: {atual / 2**30:.1f} GB passou do limite de {self.limite / 2**30:.1f} GB")
        return atual

    def resumo(self) -> dict:
        return {"etapa": self.etapa, "segundos": round(time.perf_counter() - self.inicio, 1), "pico_gb": round(self.pico / 2**30, 2), "maximo_amostrado_gb": round(self.maximo / 2**30, 2)}


@dataclass(frozen=True)
class Grade:
    largura: int
    altura: int
    transform: tuple
    crs: str

    def lonlat(self, posicoes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, _, c, _, e, f = (float(v) for v in self.transform[:6])
        lin, col = np.divmod(np.asarray(posicoes, dtype=np.int64), self.largura)
        return c + (col + 0.5) * a, f + (lin + 0.5) * e


def ler_grade(cfg: dict) -> Grade:
    dados = ler_json(arquivo_armazem(cfg, "grade.json"))
    return Grade(int(dados["largura"]), int(dados["altura"]), tuple(float(v) for v in dados["transform"]), str(dados["crs"]))
