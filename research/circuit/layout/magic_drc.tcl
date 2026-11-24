# usage: magic -dnull -noconsole -rcfile $PDK/sky130A/libs.tech/magic/sky130A.magicrc layout/magic_drc.tcl  (env GDS, TOP)
crashbackups stop
drc euclidean on
drc style drc(full)
gds read $env(GDS)
load $env(TOP)
select top cell
expand
drc check
drc catchup
set n [drc list count total]
puts "MAGIC_DRC $env(TOP) count=$n"
set why [drc listall why]
foreach {msg boxes} $why { puts "  RULE: $msg  ([llength $boxes])" }
quit -noprompt
