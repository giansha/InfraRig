param(
    [Parameter(Mandatory=$true)][string]$NemotronRoot,
    [Parameter(Mandatory=$true)][string]$Output
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $NemotronRoot).Path
$source = Join-Path $root 'strata-cache-metrics'
$build = Join-Path $root 'build-cache-metrics'
$revision = (& git -C $source rev-parse HEAD).Trim()
if ($revision -ne 'f447790e2bd9b6e3cfcea6a7e4171b8641713018') { throw "Unexpected source $revision" }
if ((& git -C $source status --porcelain --untracked-files=no)) { throw 'Tracked source has changes' }
if (Test-Path -LiteralPath $Output) { throw 'Use a new output directory' }
$out = (New-Item -ItemType Directory -Path $Output).FullName
$cpp = Join-Path $out 'nemo_model.cpp'
$code = Get-Content -LiteralPath (Join-Path $source 'src/core/nemo_model.cpp') -Raw -Encoding UTF8
$code = $code.Replace([string][char]13, '')
$needle = @'
bool NemoModel::forward(const int32_t* tokens, int64_t n, float* logits_out, std::string& err) {
    Impl& I = *impl_;
'@
$needle = $needle.Replace([string][char]13, '')
if (($code.Split([string[]]@($needle), [StringSplitOptions]::None)).Count -ne 2) {
    throw 'Could not find the unique forward entry'
}
$probe = @'
    // Read resident slots before any expert work for this token.
    if (n == 1 && std::getenv("INFRARIG_STRATA_RESIDENCY")) {
        std::fprintf(stderr, "INFRARIG_RESIDENCY %lld", (long long) pos_);
        for (const auto& layer : I.ex) {
            const auto count = std::count_if(layer.slot_of.begin(), layer.slot_of.end(),
                                             [](int32_t slot) { return slot >= 0; });
            std::fprintf(stderr, " %lld", (long long) count);
        }
        std::fprintf(stderr, "\n");
    }
'@
[IO.File]::WriteAllText($cpp, $code.Replace($needle, $needle + [char]10 + $probe), [Text.UTF8Encoding]::new($false))

$mainCpp = Join-Path $out 'nemo_main.cpp'
$main = Get-Content -LiteralPath (Join-Path $source 'src/program/nemo_main.cpp') -Raw -Encoding UTF8
$main = $main.Replace([string][char]13, '')
$function = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'strata_forced_decode.inc') -Raw -Encoding UTF8
$endNamespace = [string][char]10 + '}  // namespace' + [char]10 + [char]10 + 'int main('
$entry = '    return ppl ? run_ppl(m, ppl, ctx, chunks, bos_first, ppl_decode, ll_dump) : run_serve(m);'
if (!$main.Contains($endNamespace) -or !$main.Contains($entry)) { throw 'Could not locate benchmark entry' }
$launch = @'
    if (const char* path = std::getenv("INFRARIG_STRATA_CASE"))
        return run_infrarig_case(m, path, std::getenv("INFRARIG_STRATA_MEASURE") != nullptr);
'@
$main = $main.Replace($endNamespace, [string][char]10 + $function + $endNamespace)
[IO.File]::WriteAllText($mainCpp, $main.Replace($entry, $launch + [char]10 + $entry), [Text.UTF8Encoding]::new($false))

# Reuse the matching CMake build's untouched source objects and CUDA libraries.
# Compile only the observer translation unit outside the original build.
$vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$cuda = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3'
$obj = 'strata-nemotron.dir\Release'
$cmd = Join-Path $out 'build.cmd'
@"
@echo off
call "$vcvars" || exit /b 1
cd /d "$build" || exit /b 1
cl /nologo /c /O2 /Ob2 /MD /EHsc /fp:precise /std:c++20 /utf-8 /D NDEBUG /D STRATA_Q6K_EXPERTS=1 /I"$source\include" /I"$source\src\core" /I"$cuda\include" /I"$cuda\include\cccl" /Fo"$out\nemo_model.obj" "$cpp" || exit /b 1
cl /nologo /c /O2 /Ob2 /MD /EHsc /fp:precise /std:c++20 /utf-8 /D NDEBUG /D STRATA_Q6K_EXPERTS=1 /I"$source\include" /I"$source\src\program" /I"$cuda\include" /I"$cuda\include\cccl" /Fo"$out\nemo_main.obj" "$mainCpp" || exit /b 1
link /NOLOGO /INCREMENTAL:NO /OUT:"$out\strata-residency-probe.exe" /LIBPATH:"$cuda\lib\x64" "$out\nemo_main.obj" "$obj\NEMO_CONV_CACHE.OBJ" "$out\nemo_model.obj" Release\strata_nemotron.lib Release\strata_nemotron_kernels.lib Release\strata_nemotron_fp4.lib cudart.lib cublas.lib cublasLt.lib cudadevrt.lib cudart_static.lib kernel32.lib user32.lib advapi32.lib || exit /b 1
link /NOLOGO /INCREMENTAL:NO /OUT:"$out\strata-forced-decode.exe" /LIBPATH:"$cuda\lib\x64" "$out\nemo_main.obj" "$obj\NEMO_CONV_CACHE.OBJ" "$obj\NEMO_MODEL.OBJ" Release\strata_nemotron.lib Release\strata_nemotron_kernels.lib Release\strata_nemotron_fp4.lib cudart.lib cublas.lib cublasLt.lib cudadevrt.lib cudart_static.lib kernel32.lib user32.lib advapi32.lib
"@ | Set-Content -LiteralPath $cmd -Encoding Ascii
& cmd.exe /d /c $cmd
if ($LASTEXITCODE) { throw "Probe build failed with $LASTEXITCODE" }
Get-FileHash -LiteralPath (Join-Path $out 'strata-residency-probe.exe') -Algorithm SHA256
Get-FileHash -LiteralPath (Join-Path $out 'strata-forced-decode.exe') -Algorithm SHA256
