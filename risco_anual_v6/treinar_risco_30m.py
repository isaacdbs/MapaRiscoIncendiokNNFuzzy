# Ponto de entrada do risco anual em pixels de 30 m. Comece por main(), no fim do arquivo.
# Cada chamada executa um comando. A sequência usada na v6 está em rodada_v6.ps1.
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from pipeline import r30_atributos as atr, r30_avaliacao as aval, r30_base as base, r30_experimentos as exp, r30_mapas as mapas30, r30_preparo as preparo, r30_treino as treino, r30_tudo as tudo

COMANDOS = ("publicos", "preparar", "amostras", "protocolo", "exp900", "benchmark", "cenarios", "validar", "rolante", "calibrar", "previsao", "tudo", "mapas", "tabelas")


def cmd_publicos(cfg: dict, args) -> None:
    from pipeline import r30_publicos

    resultado = r30_publicos.executar(cfg)
    print(json.dumps({"concordancia_regra": resultado["regra"]["concordancia"], "diferencas_do_nivel1": resultado["regra"]["diferencas_do_nivel1"], "agua": resultado["agua"]}, ensure_ascii=False, indent=1))


# A rodada lê o cenário em cenario_principal.json. Na v6, F30C reúne 11 variáveis em três
# grupos: paisagem (F), histórico de fogo em 30 m (B30) e mudanças no uso da terra (C).
def cenario_principal(cfg: dict) -> str:
    caminho = base.saida(cfg) / "cenario_principal.json"
    if not caminho.exists():
        raise SystemExit("ERRO falta cenario_principal.json; rode antes: treinar_risco_30m.py cenarios")
    return base.ler_json(caminho)["cenario"]


def modelos_pedidos(cfg: dict, pedido: str | None) -> list[str]:
    if pedido is None:
        return list(cfg["modelos"])
    if pedido not in cfg["modelos"]:
        raise SystemExit(f"ERRO modelo {pedido}; validos: {cfg['modelos']}")
    return [pedido]


def anos_avaliacao(cfg: dict) -> list[int]:
    anos = set(int(a) for a in cfg["anos_rolantes"])
    pastas = int(cfg["cv"]["pastas"])
    for janela in {int(v) for v in cfg["janela_cv"].values()}:
        anos |= set([a for a in cfg["anos_trabalho"] if a <= janela][-pastas:])
    anos.add(int(cfg["protocolo"]["ano_teste"]))
    return sorted(anos)


def cmd_preparar(cfg: dict, args) -> None:
    preparo.preparar(cfg)


# Cada linha representa um pixel em um ano. X reúne os atributos e y vale 1 quando o MapBiomas
# Fogo registrou queima naquele pixel e ano. O treino sorteia as classes em proporções
# definidas e a avaliação sorteia pixels independentemente da classe.
def cmd_amostras(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    mon = base.Monitor(cfg, "amostras")
    resumo = []
    for ano in cfg["anos_trabalho"]:
        _, _, meta = treino.amostra_treino(cfg, arm, ano)
        resumo.append({"tipo": "treino", **{k: v for k, v in meta.items() if k != "colunas"}})
        mon(f"amostra de treino {ano}: {meta['positivos']} queimados + {meta['negativos']} sem queima")
    for ano in anos_avaliacao(cfg):
        _, _, meta = treino.amostra_avaliacao(cfg, arm, ano)
        resumo.append({"tipo": "avaliacao", **{k: v for k, v in meta.items() if k != "colunas"}})
        mon(f"amostra de avaliacao {ano}: {meta['n']} pixels ({100 * meta['fracao']:.1f}%)")
    pd.DataFrame(resumo).to_csv(base.saida(cfg, "tabelas") / "amostras_30m.csv", index=False)


# A interface também oferece experimentos de outras rodadas. A lista $passos do PowerShell
# identifica quais comandos produziram a entrega v6.
def cmd_protocolo(cfg: dict, args) -> None:
    exp.protocolo(cfg, atr.Armazem(cfg), base.Monitor(cfg, "protocolo"))


def cmd_exp900(cfg: dict, args) -> None:
    exp.exp900(cfg, atr.Armazem(cfg), base.Monitor(cfg, "exp900"))


def cmd_benchmark(cfg: dict, args) -> None:
    feito = base.saida(cfg, "tabelas") / "benchmark_tudo.json"
    if feito.exists() and not args.refazer:
        print(f"PULADO benchmark: ja existe {feito} (use --refazer)", flush=True)
        return
    caminho = base.saida(cfg) / "cenario_principal.json"
    cenario = base.ler_json(caminho)["cenario"] if caminho.exists() else list(cfg["cenarios"])[-1]
    resultado = tudo.benchmark(cfg, atr.Armazem(cfg), treino.colunas_do_cenario(cfg, cenario), dict(cfg["parametros_cenarios"]), base.Monitor(cfg, "benchmark"))
    print(json.dumps(resultado.get("estimativas_lineares"), ensure_ascii=False))


def cmd_cenarios(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    mon = base.Monitor(cfg, "cenarios")
    destino = base.saida(cfg, "tabelas") / "cenarios_rolante.csv"
    for cenario in cfg["cenarios"]:
        treino.rolante(cfg, arm, cfg["modelo_principal"], cenario, mon, destino, parametros=dict(cfg["parametros_cenarios"]), rotulo_parametros="parametros_cenarios")
    tabela = pd.read_csv(destino)
    tabela = tabela[tabela["cenario"].isin(list(cfg["cenarios"]))]
    janela = int(cfg["janela_cv"]["padrao"])
    medias = tabela[tabela["ano"] <= janela].groupby("cenario")["pr_auc"].mean()
    principal = str(medias.idxmax())
    resumo = {"cenario": principal, "criterio": f"maior PR-AUC medio do XGBoost com parametros fixos nos anos rolantes <= {janela}", "rotulo": treino.rotulo_treino(cfg), "pr_auc_medio": {k: float(v) for k, v in medias.items()}, "pr_auc_medio_todos_os_anos": {k: float(v) for k, v in tabela.groupby("cenario")["pr_auc"].mean().items()}}
    for tipo in ("corrigido", "fogo"):
        coluna = f"{tipo}_pr_auc"
        if coluna in tabela.columns:
            resumo[f"pr_auc_medio_rotulo_{tipo}"] = {k: float(v) for k, v in tabela[tabela["ano"] <= janela].groupby("cenario")[coluna].mean().items()}
    base.salvar_json(base.saida(cfg) / "cenario_principal.json", resumo)
    mon(f"cenario principal: {principal} ({medias.to_dict()})")


# A janela define até que ano entram dados na escolha de parâmetros. Para cada combinação, o
# código mede a PR-AUC nos anos reservados, uma medida que resume precisão e cobertura das
# queimadas ao variar o limiar. A maior média define o vencedor.
def cmd_validar(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    for modelo in modelos_pedidos(cfg, args.modelo):
        for janela in treino.janelas_do_modelo(cfg, modelo):
            treino.validar(cfg, arm, modelo, cenario, janela, base.Monitor(cfg, f"validar.{modelo}.{janela}"), args.refazer)
    treino.exportar_banco(cfg)


# Cada ajuste usa amostras anteriores ao ano avaliado. Os parâmetros vêm da janela de
# validação configurada, que na v6 termina em 2022. As previsões guardadas por rolante
# alimentam a calibração.
def cmd_rolante(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    destino = base.saida(cfg, "tabelas") / "rolante_30m.csv"
    for modelo in modelos_pedidos(cfg, args.modelo):
        treino.rolante(cfg, arm, modelo, cenario, base.Monitor(cfg, f"rolante.{modelo}"), destino, guardar=True)


def cmd_calibrar(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    for modelo in cfg.get("calibracao", {}).get("modelos", []):
        if modelo in cfg["modelos"]:
            treino.calibrar(cfg, arm, modelo, cenario, base.Monitor(cfg, f"calibrar.{modelo}"))


# Esta etapa ajusta e salva um modelo por algoritmo e ano de previsão. Na v6, o ano-alvo é
# 2026 e as amostras vêm de 2016 a 2025. A aplicação à grade inteira acontece em cmd_mapas.
def cmd_previsao(cfg: dict, args) -> None:
    if not base.anos_previsao(cfg):
        print("PULADO previsao: config sem anos_previsao", flush=True)
        return
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    for modelo in modelos_pedidos(cfg, args.modelo):
        treino.treinar_previsao(cfg, arm, modelo, cenario, base.Monitor(cfg, f"previsao.{modelo}"))


def anos_dos_mapas(cfg: dict) -> list[int]:
    return sorted(set(int(a) for a in cfg["anos_finais"]) | set(base.anos_previsao(cfg)))


def nome_tudo(cfg: dict, cenario: str, ano: int) -> str:
    return f"tudo_{cfg['modelo_principal']}_{cenario}_{int(ano)}"


def cmd_tudo(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    principal = cfg["modelo_principal"]
    colunas = treino.colunas_do_cenario(cfg, cenario)
    destino = base.saida(cfg, "tabelas") / "tudo_30m.csv"
    feitos = treino.anos_feitos(destino)
    for ano in cfg["anos_finais"]:
        mon = base.Monitor(cfg, f"tudo.{ano}")
        nome = nome_tudo(cfg, cenario, ano)
        janela = treino.janela_do_ano(cfg, principal, ano)
        if not tudo.existe(cfg, nome):
            parametros = treino.vencedor(cfg, principal, cenario, janela)
            tudo.treinar(cfg, arm, [a for a in cfg["anos_trabalho"] if a < ano], colunas, parametros, nome, mon)
        if int(ano) in feitos:
            continue
        booster, meta = tudo.carregar(cfg, nome)
        Xa, ya, info = treino.dados_avaliacao(cfg, arm, ano, colunas)
        p = treino.prever(tudo.Prevedor(booster), Xa)
        linha = {"ano": int(ano), "cenario": cenario, "modelo": f"{principal}_tudo", "modo": meta["modo"], "fracao_negativos": meta.get("fracao_negativos"), "treino": f"{meta['anos'][0]}-{meta['anos'][-1]}", "linhas_treino": meta["linhas"], "queimadas_treino": meta["queimadas"], "pixels_representados": meta.get("pixels_representados"), "parametros": f"cv<={janela}", "parametros_json": json.dumps(meta["parametros"], sort_keys=True), "dispositivo": meta["dispositivo"], **treino.metricas(ya, p, info["fracao"]), "segundos_matriz": meta["segundos_matriz"], "segundos_treino": meta["segundos_treino"]}
        treino.anexar(destino, linha)
        mon(f"{nome}: pr_auc={linha['pr_auc']:.5f} roc={linha['roc_auc']:.4f} captura_1%={linha['captura_1%']:.3f}")


# A previsão precisa das mesmas colunas, na mesma ordem do treino. Cada Entrada reúne o modelo
# salvo, essas colunas e os ajustes que se aplicam ao modelo e ao ano.
def entradas_do_ano(cfg: dict, cenario: str, ano: int, apenas_principal: bool, suavizados: set[str]) -> dict[str, aval.Entrada]:
    import joblib

    entradas = {}
    principal = cfg["modelo_principal"]
    for modelo in cfg["modelos"]:
        if apenas_principal and modelo != principal:
            continue
        caminho = treino.arquivo_modelo(cfg, modelo, cenario, ano)
        if caminho.exists():
            dados = joblib.load(caminho)
            calibracao = treino.ler_calibracao(cfg, modelo, cenario, ano) if modelo in cfg.get("calibracao", {}).get("modelos", []) else None
            descricao = {"modelo": modelo, "cenario": cenario, "rotulo": treino.rotulo_treino(cfg), "amostragem": f"1:{dados['razao']} com correcao de prior", "treino": f"{dados['anos'][0]}-{dados['anos'][-1]}"}
            entradas[f"{modelo}_{cenario}"] = aval.Entrada(dados["modelo"], list(dados["colunas"]), float(dados["beta"]), descricao, suavizar=modelo in suavizados, calibracao=calibracao)
    nome = nome_tudo(cfg, cenario, ano)
    if tudo.existe(cfg, nome):
        booster, meta = tudo.carregar(cfg, nome)
        entradas[f"{principal}_tudo_{cenario}"] = aval.Entrada(tudo.Prevedor(booster), list(meta["colunas"]), None, {"modelo": f"{principal}_tudo", "cenario": cenario, "amostragem": f"todos os pixels ({meta['modo']}, fracao {meta.get('fracao_negativos')})", "treino": f"{meta['anos'][0]}-{meta['anos'][-1]}"}, suavizar=True)
    return entradas


def cmd_mapas(cfg: dict, args) -> None:
    arm = atr.Armazem(cfg)
    cenario = cenario_principal(cfg)
    principal = cfg["modelo_principal"]
    figuras = [principal] + [m for m in (args.figuras.split(",") if args.figuras else []) if m != principal]
    for modelo in figuras:
        if modelo not in cfg["modelos"]:
            raise SystemExit(f"ERRO --figuras: modelo {modelo}; validos: {cfg['modelos']}")
    anos = anos_dos_mapas(cfg)
    for ano in anos:
        entradas = entradas_do_ano(cfg, cenario, ano, args.apenas_principal, set(figuras))
        if not entradas:
            print(f"AVISO nenhum modelo salvo para {ano}; rode rolante e tudo antes", flush=True)
            continue
        # Calcula em blocos um valor para cada pixel válido. r30_mapas.gerar usa esses valores
        # e o histograma do ano para produzir as figuras e os GeoTIFFs.
        aval.prever_mapas(cfg, arm, ano, entradas, base.Monitor(cfg, f"mapas.prever.{ano}"))
    suave = aval.SUFIXO_SUAVE
    rotulos = {f"{principal}_{cenario}": f"{principal} {cenario} (treino 1:{cfg['razao_por_modelo'][principal]})", f"{principal}_tudo_{cenario}": f"{principal} {cenario} (treino com todos os pixels)"}
    for modelo in figuras[1:]:
        rotulos[f"{modelo}_{cenario}"] = f"{modelo} {cenario} (treino 1:{cfg['razao_por_modelo'][modelo]})"
    tem_clima = any(c in atr.CLIMA for c in treino.colunas_do_cenario(cfg, cenario))
    nomes = {}
    for nome, rotulo in rotulos.items():
        if tem_clima:
            nomes[nome + suave] = rotulo + ", clima suavizado"
            nomes[nome] = rotulo + ", sem suavizar"
        else:
            nomes[nome] = rotulo + ", sem clima"
    etiquetas = {nome: {"modelo": nome, "cenario": cenario, "rotulo_de_treino": treino.rotulo_treino(cfg), "resolucao": "30 m (grade do MapBiomas do professor)", "crs": arm.grade.crs, "suavizacao_do_clima": "media da previsao sobre a incerteza do clima de 0,1 grau" if nome.endswith(suave) else ("nenhuma" if tem_clima else "modelo sem clima")} for nome in nomes}
    geotiff = {n for n in nomes if n.endswith(suave)} if tem_clima else set(nomes)
    mapas30.gerar(cfg, arm, nomes, anos, etiquetas, base.Monitor(cfg, "mapas.figuras"), geotiff=geotiff)


def _v2_referencia(cfg: dict) -> pd.DataFrame:
    caminho = base.no_projeto(cfg["avaliacao_v2"])
    if not caminho.exists():
        return pd.DataFrame()
    v2 = pd.read_csv(caminho)
    v2 = v2[(v2["recorte"] == "acre") & (v2["ano"].isin(cfg["anos_rolantes"]))]
    colunas = {"pr_auc": "pr_auc", "roc_auc": "roc_auc", "det@1%": "captura_1%", "det@5%": "captura_5%", "det@10%": "captura_10%", "prevalencia": "prevalencia", "n_positivos": "positivos", "n_celulas": "n"}
    v2 = v2[["ano", "cenario", "modelo"] + list(colunas)].rename(columns=colunas)
    v2.insert(0, "fonte", "v2_900m")
    return v2


# Reúne as avaliações disponíveis. A coluna fonte distingue modelos treinados a 900 m dos
# resultados a 30 m que foram agrupados para comparação a 900 m.
def cmd_tabelas(cfg: dict, args) -> None:
    pasta = base.saida(cfg, "tabelas")
    treino.exportar_banco(cfg)
    mapas_tab = aval.tabela_resumos(cfg)
    if not mapas_tab.empty:
        mapas_tab.to_csv(pasta / "avaliacao_mapas_30m.csv", index=False)
    v2 = _v2_referencia(cfg)
    partes = []
    if not v2.empty:
        partes.append(v2)
    if not mapas_tab.empty:
        nivel900 = mapas_tab[mapas_tab["nivel"] == "900m"].copy()
        nivel900.insert(0, "fonte", "30m_agregado_900m")
        partes.append(nivel900[["fonte", "ano", "cenario", "modelo", "nome", "pr_auc", "roc_auc", "captura_1%", "captura_5%", "captura_10%", "prevalencia", "positivos", "n"]])
    if (pasta / "exp900_mapbiomas.csv").exists():
        e9 = pd.read_csv(pasta / "exp900_mapbiomas.csv")
        e9 = e9.rename(columns={"variante": "cenario"})
        e9.insert(0, "fonte", "exp900_treino_2016+")
        e9["modelo"] = "XGBoost"
        partes.append(e9[["fonte", "ano", "cenario", "modelo", "pr_auc", "roc_auc", "captura_1%", "captura_5%", "captura_10%", "prevalencia", "positivos", "n"]])
    if partes:
        pd.concat(partes, ignore_index=True).sort_values(["ano", "fonte", "cenario", "modelo"]).to_csv(pasta / "comparacao_900m.csv", index=False)
    resumo = {"config": cfg["_arquivo"], "grade": base.ler_json(base.arquivo_armazem(cfg, "grade.json"))}
    caminho = base.saida(cfg) / "cenario_principal.json"
    if caminho.exists():
        resumo["cenario_principal"] = base.ler_json(caminho)
    for nome in ("rolante_30m.csv", "tudo_30m.csv", "cenarios_rolante.csv"):
        if (pasta / nome).exists():
            tabela = pd.read_csv(pasta / nome)
            resumo[nome] = tabela.groupby(["cenario", "modelo"])[["pr_auc", "roc_auc", "captura_1%"]].mean().reset_index().to_dict(orient="records")
    base.salvar_json(base.saida(cfg) / "resumo_30m.json", resumo)
    print(json.dumps(resumo, ensure_ascii=False, indent=1, default=str)[:4000])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="treinar_risco_30m.py", description="Risco anual de incendio do Acre em 30 m com os dados do professor")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="comando", required=True)
    for nome in COMANDOS:
        p = sub.add_parser(nome)
        if nome in ("validar", "rolante", "previsao"):
            p.add_argument("--modelo", default=None)
        if nome in ("validar", "benchmark"):
            p.add_argument("--refazer", action="store_true")
        if nome == "mapas":
            p.add_argument("--apenas-principal", dest="apenas_principal", action="store_true")
            p.add_argument("--figuras", default=None)
    args = parser.parse_args(argv)
    base.liberar_processador()
    base.manter_acordado()
    cfg = base.carregar_config(args.config)
    # O Python monta o nome da função a partir do comando. Por exemplo, publicos chama
    # cmd_publicos(), que encaminha a configuração para r30_publicos.executar().
    globals()[f"cmd_{args.comando}"](cfg, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
