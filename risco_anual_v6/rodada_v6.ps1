# Roteiro da rodada científica de 30 m. Os números de -APartir e -Ate correspondem às posições
# em $passos, começando em 1. Por exemplo, o passo 4 monta as amostras.
param([int]$APartir = 1, [int]$Ate = 99, [switch]$Retomar)
$ErrorActionPreference = "Continue"
# Ajuste $raiz para a pasta do pipeline e $PY para o executável do Python. $prog guarda o
# resumo usado na retomada e $log guarda a saída completa de cada etapa.
$raiz = "C:\Users\SEU_USUARIO\OneDrive\Desktop\PesquisaIncendio"
$PY = "C:\Users\SEU_USUARIO\AppData\Local\Programs\Python\Python311\python.exe"
$pasta = Join-Path $raiz ".agents\tasks\risco-30m"
$prog = Join-Path $pasta "progresso_rodada_v6.txt"
$log = Join-Path $pasta "log_rodada_v6.txt"
Set-Location $raiz
$env:PYTHONUTF8 = "1"
$C = "config_risco_30m_v6.json"
$R = "treinar_risco_30m.py"
# Leia esta lista de cima para baixo. Cada entrada reúne o nome que aparece no registro e os
# argumentos enviados ao Python. Uma etapa pode usar arquivos gravados pelas anteriores.
$passos = @(
    @("publicos", @($R, "--config", $C, "publicos")),
    # O script de altitude está em analises/altitude_copernicus.py nesta cópia. O caminho da
    # chamada abaixo segue o arranjo do ambiente original. A etapa completa as lacunas antes
    # de preparar a grade comum.
    @("altitude", @(".agents\tasks\risco-30m\v6\altitude_copernicus.py", "--config", $C)),
    @("preparar", @($R, "--config", $C, "preparar")),
    @("amostras", @($R, "--config", $C, "amostras")),
    # validar compara candidatos e registra os parâmetros vencedores em SQLite. Em rolante,
    # cada modelo é ajustado de novo com amostras anteriores ao ano que está sendo avaliado.
    @("validar XGBoost", @($R, "--config", $C, "validar", "--modelo", "XGBoost")),
    @("rolante XGBoost", @($R, "--config", $C, "rolante", "--modelo", "XGBoost")),
    @("validar RandomForest", @($R, "--config", $C, "validar", "--modelo", "RandomForest")),
    @("rolante RandomForest", @($R, "--config", $C, "rolante", "--modelo", "RandomForest")),
    # As previsões históricas permitem ajustar a escala dos valores do Random Forest. Depois,
    # previsao salva os modelos do ano-alvo e mapas aplica esses modelos aos pixels.
    @("calibrar", @($R, "--config", $C, "calibrar")),
    @("previsao", @($R, "--config", $C, "previsao")),
    @("mapas", @($R, "--config", $C, "mapas", "--figuras", "RandomForest")),
    @("tabelas", @($R, "--config", $C, "tabelas"))
)
# Com -Retomar, o script procura no registro a primeira etapa sem uma linha FIM com rc=0. A
# execução segue dali até -Ate. O registro indica o sucesso da chamada anterior. Ele não
# confere se os arquivos gerados ainda existem.
if ($Retomar) {
    $feitos = @{}
    if (Test-Path -LiteralPath $prog) {
        foreach ($linha in Get-Content -LiteralPath $prog -Encoding UTF8) {
            if ($linha -match " FIM (\d+) .* rc=0 ") { $feitos[[int]$Matches[1]] = $true }
        }
    }
    $APartir = $passos.Count + 1
    for ($k = 1; $k -le $passos.Count; $k++) {
        if (-not $feitos.ContainsKey($k)) { $APartir = $k; break }
    }
    if ($APartir -gt $passos.Count) { exit 0 }
}
Add-Content -LiteralPath $prog -Value ((Get-Date).ToString("s") + " RODADA INICIADA a partir do passo " + $APartir + " ate " + $Ate) -Encoding UTF8
$i = 0
$falhou = $false
foreach ($p in $passos) {
    $i += 1
    if ($i -lt $APartir -or $i -gt $Ate) { continue }
    $ini = Get-Date
    Add-Content -LiteralPath $prog -Value ($ini.ToString("s") + " INICIO " + $i + " " + $p[0]) -Encoding UTF8
    Add-Content -LiteralPath $log -Value ("===== " + $ini.ToString("s") + " " + $p[0]) -Encoding UTF8
    # O progresso registra início, duração e código de saída de cada passo. A saída detalhada
    # do Python vai para o log, inclusive mensagens de erro.
    $cli = @("-B", "-u") + $p[1]
    & $PY @cli 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $log -Append -Encoding utf8
    $rc = $LASTEXITCODE
    $fim = Get-Date
    $dur = [math]::Round(($fim - $ini).TotalMinutes, 1)
    Add-Content -LiteralPath $prog -Value ($fim.ToString("s") + " FIM " + $i + " " + $p[0] + " rc=" + $rc + " dur=" + $dur + " min") -Encoding UTF8
    if ($rc -ne 0) {
        Add-Content -LiteralPath $prog -Value ((Get-Date).ToString("s") + " ABORTADO no passo " + $i) -Encoding UTF8
        $falhou = $true
        break
    }
}
if (-not $falhou -and $i -ge $passos.Count -and $Ate -ge $passos.Count) { Add-Content -LiteralPath $prog -Value ((Get-Date).ToString("s") + " TERMINOU") -Encoding UTF8 }
