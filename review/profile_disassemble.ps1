$toolRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin'
$env:PATH = "$toolRoot;$env:PATH"
& (Join-Path $toolRoot 'cuobjdump.exe') --dump-sass "$env:TEMP\infrarig-diagnostic.elf" | Set-Content -Encoding utf8 "$env:TEMP\infrarig-diagnostic-sass.txt"
exit $LASTEXITCODE
