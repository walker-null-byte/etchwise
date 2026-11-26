"""Process-node table. ALL numbers are rough public-information estimates, editable here.

Fields
  density   achieved logic density in MTr/mm^2 for a LARGE, hardwired-style die (not peak
            library density). Anchored on real big dies: N4 ~98 (H100: 80B tr / 814 mm^2),
            N6 ~65 (Taalas HC1: ~53B tr / ~815 mm^2), N7 ~65 (A100: 54B / 826 mm^2),
            12nm ~26 (V100: 21B / 815 mm^2), 16nm ~25 (P100: 15.3B / 610 mm^2),
            28nm ~13 (GM200: 8B / 601 mm^2), 40nm ~5.7 (GF100: 3B / 529 mm^2),
            65nm / 130nm extrapolated by ~2x-4x per node.
  sram_bitcell_um2  6T SRAM bitcell area in um^2 (published foundry numbers; 12nm/40nm interpolated).
  wafer_usd 300 mm wafer price (industry-analyst estimates; 130nm/65nm priced as 300mm too).
  mask_nre_usd  full mask-set cost (estimates; real quotes vary 2x).
  d0        defect density per cm^2 (~0.1 for leading edge, ~0.07 mature).
  pj_per_mac  energy of one 4-bit-weight x 8-bit-act MAC incl. local wires, pJ (very rough, scales
              with CV^2; hardwired designs avoid weight fetch so this is mostly switching).
  sram_overhead  multiplier from bitcell area to array area (sense amps, decoders, redundancy).
  cpp_nm / mp_nm  contacted poly pitch and minimum (M1/Mx) metal pitch, nm (rough public values;
            N7/N6 57/40, N5/N4 51/28, 16/12nm 90/64, 28nm 117/90, 40nm 162/120, 65nm 250/180,
            130nm = SKY130 tracks 460/340). One "grid unit" GU = cpp*mp; memory cells scale with it:
            6T SRAM bitcell / GU is 11-15 at every node in this table (see opentalas/arch/rom.py).
  eng_nre_usd  ENGINEERING NRE (design + verification + licensed IP + bring-up/test development, excluding masks)
            for ONE die design at that node. ASSUMPTION, not a quote: sized for a simple, regular streaming chip
            (hardwired ROM + lane array + LPDDR/host IP), far below full-SoC figures (commonly quoted analyst
            numbers for a complex SoC are of order $50M at 28nm and $200M+ at 7nm, including software; recalled, not
            verified). N6: ~100 engineer-years (~$25M) + ~$5M PHY/host IP licences; 28nm about a quarter of that.
  n_metal   thin routing layers at ~minimum pitch that a ROM array can use for select lines (assumed).
"""
RETICLE_MM2 = 858.0
WAFER_DIAMETER_MM = 300.0
SRAM_ARRAY_OVERHEAD = 1.6

NODES = {
    #        density  bitcell  wafer$   maskNRE$   D0    pJ/MAC
    "N4":   dict(density=98.0, bitcell=0.021, wafer=17000, nre=25e6,  d0=0.10, pj=0.05, cpp_nm=51,  mp_nm=28,  eng_nre_usd=50e6, n_metal=4),
    "N6":   dict(density=65.0, bitcell=0.027, wafer=10000, nre=12e6,  d0=0.10, pj=0.07, cpp_nm=57,  mp_nm=40,  eng_nre_usd=30e6, n_metal=4),
    "N7":   dict(density=65.0, bitcell=0.027, wafer=9500,  nre=10e6,  d0=0.10, pj=0.08, cpp_nm=57,  mp_nm=40,  eng_nre_usd=30e6, n_metal=4),
    "12nm": dict(density=26.0, bitcell=0.062, wafer=5500,  nre=4e6,   d0=0.08, pj=0.14, cpp_nm=90,  mp_nm=64,  eng_nre_usd=15e6, n_metal=4),
    "16nm": dict(density=25.0, bitcell=0.074, wafer=6000,  nre=5e6,   d0=0.08, pj=0.15, cpp_nm=90,  mp_nm=64,  eng_nre_usd=15e6, n_metal=4),
    "28nm": dict(density=13.0, bitcell=0.12,  wafer=3000,  nre=1.5e6, d0=0.07, pj=0.35, cpp_nm=117, mp_nm=90,  eng_nre_usd=8e6, n_metal=4),
    "40nm": dict(density=5.7,  bitcell=0.24,  wafer=2500,  nre=0.8e6, d0=0.07, pj=0.6,  cpp_nm=162, mp_nm=120, eng_nre_usd=5e6, n_metal=3),
    "65nm": dict(density=2.5,  bitcell=0.52,  wafer=2000,  nre=0.4e6, d0=0.07, pj=1.2,  cpp_nm=250, mp_nm=180, eng_nre_usd=3e6, n_metal=3),
    "130nm": dict(density=0.5, bitcell=2.0,   wafer=1500,  nre=0.15e6, d0=0.07, pj=3.0, cpp_nm=460, mp_nm=340, eng_nre_usd=1.5e6, n_metal=2),
}


def grid_unit_um2(node) -> float:
    """cpp x min metal pitch in um^2 (the scaling unit for memory cells)."""
    n = NODES[node]
    return n["cpp_nm"] * n["mp_nm"] * 1e-6


def get_nodes(spec):
    if spec in (None, "all"):
        return list(NODES)
    names = [s.strip() for s in spec.split(",")]
    lower = {k.lower(): k for k in NODES}
    out = []
    for n in names:
        if n.lower() not in lower:
            raise KeyError(f"unknown node {n!r}; available: {list(NODES)}")
        out.append(lower[n.lower()])
    return out
