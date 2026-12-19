# AVX-512 against AVX2 on the i7-1165G7, Windows power mode "Best performance", 7 rounds.
# Same cases as the Ryzen 9 9950X run of 2026-11-26. Restores the "Balanced" power mode at the end.
$ErrorActionPreference = 'Stop'
Add-Type -Namespace PM -Name Api -MemberDefinition @'
[DllImport("powrprof.dll")] public static extern uint PowerGetEffectiveOverlayScheme(out Guid g);
[DllImport("powrprof.dll")] public static extern uint PowerSetActiveOverlayScheme(Guid g);
'@
$best     = [Guid]'ded574b5-45a0-4f42-8737-46345c09c238'
$balanced = [Guid]::Empty
$bench = 'C:\Development\otfft\build-avx512\Release\otfft_bench.exe'
Set-Location $PSScriptRoot
$libs = 'OTFFT-avx2', 'OTFFT-avx512'
function Get-Mode { $g = [Guid]::Empty; [void][PM.Api]::PowerGetEffectiveOverlayScheme([ref]$g); $g }
try {
    $r = [PM.Api]::PowerSetActiveOverlayScheme($best)
    "$(Get-Date -f HH:mm:ss) set Best performance: result $r, mode now $(Get-Mode)"
    foreach ($round in 1..7) {
        Start-Sleep -Seconds 30
        # alternate the order so neither backend always runs first
        $order = if ($round % 2) { $libs } else { $libs[1], $libs[0] }
        foreach ($lib in $order) {
            "$(Get-Date -f HH:mm:ss) t1 $lib r$round"
            $p = Start-Process $bench -ArgumentList "--kinds complex,real,dct --sizes pow2,smooth,prime --lib $lib --threads 1 --csv t1-$lib-r$round.csv" `
                 -RedirectStandardError "t1-$lib-r$round.log" -NoNewWindow -PassThru
            $p.ProcessorAffinity = 4   # logical CPU 2; set right after start, before the timed loops
            $p.WaitForExit()
        }
        foreach ($lib in $order) {
            "$(Get-Date -f HH:mm:ss) t4 $lib r$round"
            $p = Start-Process $bench -ArgumentList "--kinds complex --sizes pow2 --min-n 65536 --lib $lib --threads 4 --csv t4-$lib-r$round.csv" `
                 -RedirectStandardError "t4-$lib-r$round.log" -NoNewWindow -PassThru
            $p.WaitForExit()
        }
    }
}
finally {
    $r = [PM.Api]::PowerSetActiveOverlayScheme($balanced)
    "$(Get-Date -f HH:mm:ss) restored Balanced: result $r, mode now $(Get-Mode)"
}
