# AVX-512 backend with 512-bit vectors (MSVC /arch:AVX512) against the same backend limited to 256 bits
# (/arch:AVX512 /vlen=256 and the 512-bit helpers of otfft_misc.h emulated with two 256-bit halves, OTFFT_EMULATE_ZMM) and against AVX2, on the i7-1165G7. Windows power mode "Best performance",
# 7 rounds, one thread pinned to logical CPU 2, then 4 threads. Restores "Balanced" at the end.
$ErrorActionPreference = 'Stop'
Add-Type -Namespace PM -Name Api -MemberDefinition @'
[DllImport("powrprof.dll")] public static extern uint PowerGetEffectiveOverlayScheme(out Guid g);
[DllImport("powrprof.dll")] public static extern uint PowerSetActiveOverlayScheme(Guid g);
'@
$best     = [Guid]'ded574b5-45a0-4f42-8737-46345c09c238'
$balanced = [Guid]::Empty
function Get-Mode { $g = [Guid]::Empty; [void][PM.Api]::PowerGetEffectiveOverlayScheme([ref]$g); $g }
Set-Location $PSScriptRoot

# variant name -> benchmark program and library it times
$normal = 'C:\Development\otfft\build-avx512\Release\otfft_bench.exe'
$vlen   = Join-Path $env:TEMP 'claude\s\650509693233\scratchpad\otfft-vlen256\build\Release\otfft_bench.exe'
$variants = [ordered]@{
    'avx2'    = @($normal, 'OTFFT-avx2')
    'zmm512'  = @($normal, 'OTFFT-avx512')
    'ymm256'  = @($vlen,   'OTFFT-avx512')
}
$names = @($variants.Keys)
$orders = @(@(0,1,2), @(1,2,0), @(2,0,1), @(0,2,1), @(2,1,0), @(1,0,2), @(0,1,2))

function Invoke-Bench($exe, $argList, $log, [int]$affinity) {
    $p = Start-Process $exe -ArgumentList $argList -RedirectStandardError $log -NoNewWindow -PassThru
    $null = $p.Handle   # without this Windows PowerShell reports no ExitCode after the process ends
    if ($affinity) { $p.ProcessorAffinity = $affinity }   # set right after start, before the timed loops
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "$exe $argList exited with $($p.ExitCode)" }
}

try {
    $r = [PM.Api]::PowerSetActiveOverlayScheme($best)
    "$(Get-Date -f HH:mm:ss) set Best performance: result $r, mode now $(Get-Mode)"
    foreach ($round in 1..7) {
        Start-Sleep -Seconds 30
        $order = $orders[$round - 1] | ForEach-Object { $names[$_] }
        foreach ($v in $order) {
            "$(Get-Date -f HH:mm:ss) t1 $v r$round"
            Invoke-Bench $variants[$v][0] "--kinds complex,real,dct --sizes pow2,smooth,prime --lib $($variants[$v][1]) --threads 1 --csv t1-$v-r$round.csv" "t1-$v-r$round.log" 4
        }
        foreach ($v in $order) {
            "$(Get-Date -f HH:mm:ss) t4 $v r$round"
            Invoke-Bench $variants[$v][0] "--kinds complex --sizes pow2 --min-n 65536 --lib $($variants[$v][1]) --threads 4 --csv t4-$v-r$round.csv" "t4-$v-r$round.log" 0
        }
    }
}
finally {
    $r = [PM.Api]::PowerSetActiveOverlayScheme($balanced)
    "$(Get-Date -f HH:mm:ss) restored Balanced: result $r, mode now $(Get-Mode)"
}
