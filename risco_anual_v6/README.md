# Risco anual de incêndio em 30 m no Acre — versão 6

Esta pasta contém o código científico da entrega v6, com comentários para leitura. A v6 usa os limites municipais do IBGE de 2024 e o cenário F30C. O cenário reúne 11 atributos de paisagem, histórico de fogo em 30 m e mudanças no uso da terra. O alvo é a queima anual registrada pelo MapBiomas Fogo.

## Como seguir o código

1. Abra [rodada_v6.ps1](rodada_v6.ps1) e leia a lista `$passos`. Cada entrada mostra a ordem, o comando e sua configuração.
2. Em [treinar_risco_30m.py](treinar_risco_30m.py), a função `main()` lê o comando, carrega o [JSON da v6](config_risco_30m_v6.json) e chama a função `cmd_*` correspondente.
3. `publicos` usa [r30_publicos.py](pipeline/r30_publicos.py) para recortar o MapBiomas, padronizar as classes de cobertura e calcular a distância até a água. [altitude_copernicus.py](analises/altitude_copernicus.py) preenche lacunas de altitude antes do preparo.
4. [r30_preparo.py](pipeline/r30_preparo.py) fixa uma grade comum e separa a posição de cada pixel válido dos dados usados no modelo. [r30_atributos.py](pipeline/r30_atributos.py) usa essa posição para juntar os atributos e o rótulo de um pixel em um ano.
5. [r30_treino.py](pipeline/r30_treino.py) sorteia amostras, seleciona parâmetros, avalia os modelos e treina para o ano de previsão. A escolha de parâmetros usa a janela até 2022. A avaliação rolante ajusta os modelos com amostras anteriores ao ano avaliado. Para o alvo de 2026, o treino usa amostras de 2016 a 2025.
6. [r30_avaliacao.py](pipeline/r30_avaliacao.py) aplica os modelos em blocos de pixels e registra a distribuição dos valores do mapa. [r30_mapas.py](pipeline/r30_mapas.py) grava a primeira banda do GeoTIFF com o valor em escala percentual e a segunda com o índice percentil derivado dessa distribuição. Por exemplo, um índice 90 indica uma posição perto dos 10% maiores valores do mapa. Quando há coeficientes para o ano, o Random Forest recebe calibração temporal. O XGBoost usa a correção de amostragem.

## Preparação para executar

O roteiro reproduz a organização da execução original em Windows com Python 3.11. Os caminhos com `SEU_USUARIO` são exemplos. Ajuste `$raiz` para esta pasta, `$PY` para o interpretador local, a pasta de logs e o caminho da etapa de altitude na lista `$passos`. Para rodar o script de altitude em `analises/`, inclua esta pasta do projeto em `PYTHONPATH` para que o script encontre o módulo `pipeline`.

A configuração aponta para insumos locais e públicos, incluindo o limite do IBGE, os rasters de referência, altitude e estradas, as cicatrizes, as grades auxiliares e as bases climáticas usadas pelo preparo. O cenário F30C usa as variáveis dos grupos F, B30 e C. O preparo também produz camadas auxiliares para o fluxo de avaliação. Configure os diretórios de entrada e saída de acordo com a estrutura e a disponibilidade dos dados da sua máquina.

O comando `validar` lê o cenário selecionado em `cenario_principal.json`, sob a pasta definida em `saida`. Para seguir a escolha da entrega, esse arquivo deve conter `{"cenario": "F30C"}`. A execução requer o ambiente científico com NumPy, pandas, SciPy, scikit-learn, XGBoost, GeoPandas, Rasterio, PyProj, Matplotlib, psutil, Joblib e suporte a Parquet (PyArrow).

Esta publicação inclui os scripts da rodada, a configuração de referência e os módulos Python do pipeline. Bases, caches, modelos, relatórios e mapas são arquivos da entrega científica mantidos à parte.
