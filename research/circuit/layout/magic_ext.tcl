# Parasitic C extraction of COL_<variant> (16 rows). env GDS, TOP, OUTSP.
crashbackups stop
gds read $env(GDS)
load $env(TOP)
select top cell
flatten FLAT
load FLAT
extract style ngspice(si)
extract do capacitance
extract do coupling
extract all
ext2spice lvs
ext2spice cthresh 0
ext2spice extresist off
ext2spice -o $env(OUTSP)
quit -noprompt
