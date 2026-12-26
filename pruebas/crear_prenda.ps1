# Túnica de ensayo en OBJ, Y vertical. La escala y la posición se exageran
# para que el ensamblaje dependa de los huesos y de la superficie corporal.
param([Parameter(Mandatory)][string]$Salida)
$ErrorActionPreference = 'Stop'
$n = 48
$perfil = @(
    # Altura, radio lateral, profundidad, centro delante-atrás.
    @(0,    .162, .118,  .000),
    @(.04,  .165, .120,  .000),
    @(.07,  .157, .111, -.001),
    @(.23,  .129, .089, -.020),
    @(.36,  .113, .081, -.032),
    @(.43,  .114, .079, -.032),
    @(.57,  .120, .089, -.030),
    @(.68,  .134, .100, -.027),
    @(.75,  .138, .098, -.020),
    @(.83,  .143, .090, -.006),
    @(.91,  .146, .073,  .009),
    @(.96,  .129, .060,  .020),
    @(1,    .070, .052,  .024)
)
$obj = [System.Collections.Generic.List[string]]::new()
$obj.Add('o Tunica')
foreach ($f in $perfil) {
    for ($i=0; $i -lt $n; $i++) {
        $a = $i * 2 * [Math]::PI / $n
        $x = 18 + 10 * $f[1] * [Math]::Cos($a)
        $y = -9 + 4.2 * $f[0]
        $z = 22 - 10 * ($f[3] + $f[2] * [Math]::Sin($a))
        $obj.Add([string]::Format([cultureinfo]::InvariantCulture, 'v {0:F6} {1:F6} {2:F6}', $x, $y, $z))
    }
}
for ($j=0; $j -lt $perfil.Count - 1; $j++) {
    for ($i=0; $i -lt $n; $i++) {
        $a = ($i + 0.5) * 2 * [Math]::PI / $n
        # Aberturas laterales para los brazos.
        if ($perfil[$j][0] -ge .75 -and $perfil[$j][0] -lt .96 -and [Math]::Abs([Math]::Cos($a)) -gt .80) { continue }
        $u = $j * $n + $i + 1
        $v = $j * $n + ($i + 1) % $n + 1
        $obj.Add("f $u $v $($v+$n) $($u+$n)")
    }
}
[IO.File]::WriteAllLines([IO.Path]::GetFullPath($Salida), $obj, [Text.Encoding]::ASCII)
