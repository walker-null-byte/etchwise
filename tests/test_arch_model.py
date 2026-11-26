import json
from pathlib import Path
import pytest
from opentalas.frontend import load_hf_config
from opentalas.arch import rom
from opentalas.arch.stream_rom import StreamROMConfig, stream_rom, LANE_TR
from opentalas.nodes import NODES, grid_unit_um2

CFG = Path(__file__).resolve().parent.parent / "examples" / "configs"
LANE_JSON = Path(__file__).resolve().parent.parent / "research" / "hw" / "lane_synth.json"


def test_rom_calibration():
    c = rom.calibration_check()
    assert abs(c["ankhdjet_model_gu"] - c["ankhdjet_cell_gu"]) / c["ankhdjet_cell_gu"] < 0.01
    assert all(10 < v < 16 for v in c["sram_gu"].values())          # memory cells track cpp*mp
    for node in NODES:
        o, m, p = (rom.um2_per_bit("binary", 1, k, node) for k in ("opt", "central", "pess"))
        assert o < m < p
        assert m < NODES[node]["bitcell"] * 1.6                     # ROM denser than an SRAM array


def test_onehot_tradeoff():
    for corner in ("opt", "central", "pess"):
        t = {b: g for _, b, g in rom.onehot_table(corner, "N6", 7)}
        assert min(t[2], t[3]) < t[1]          # a few bits per transistor beats binary per bit
        assert t[7] > t[1]                     # but tracks grow as 2^b, so large b loses


def test_stream_rom_breakdown_sums():
    spec = load_hf_config(CFG / "llama-3.1-8b.json")
    for kv in ("sram", "lpddr"):
        r = stream_rom(spec, "N6", StreamROMConfig(bpw=3.0, tps=150, kv=kv, kv_bits=8, ctx=8192), max_die=858)
        parts = sum(r[k] for k in ("rom_mm2", "kv_mm2", "lanes_mm2", "attn_mm2", "phy_mm2", "io_mm2", "misc_mm2"))
        assert abs(parts - r["total_mm2"]) < 1e-6 * r["total_mm2"]
        assert all(d.area <= 858 + 1e-6 for d in r["dies"])
    # 8K ctx, int8 KV, 150 tok/s: 8B needs ~0.54 GB of KV read per token -> ~81 GB/s > 68 GB/s x64 budget
    assert not r["kv_bw_ok"] and 75 < r["kv_gbps"] < 85
    r4 = stream_rom(spec, "N6", StreamROMConfig(bpw=3.0, tps=150, kv="lpddr", kv_bits=8, ctx=4096))
    assert r4["kv_bw_ok"]


def test_stream_rom_monotonic():
    spec = load_hf_config(CFG / "llama-3.2-1b.json")
    a = lambda **k: stream_rom(spec, "N6", StreamROMConfig(**k))["total_mm2"]
    assert a(bpw=2.5) < a(bpw=3.6) < a(bpw=4.5)
    assert a(tps=150) < a(tps=17000)
    assert a(corner="opt") < a(corner="central") < a(corner="pess")
    assert a(kv="lpddr") < a(kv="sram")


def test_embed_external_only_untied():
    s8 = load_hf_config(CFG / "llama-3.1-8b.json")
    s1 = load_hf_config(CFG / "llama-3.2-1b.json")
    r = lambda s, e: stream_rom(s, "N6", StreamROMConfig(bpw=3.0, embed=e))
    assert r(s8, "external")["rom_bits"] < r(s8, "rom")["rom_bits"]
    assert r(s1, "external")["rom_bits"] == r(s1, "rom")["rom_bits"] and r(s1, "external")["notes"]


@pytest.mark.skipif(not LANE_JSON.exists(), reason="run research/hw/run_lanes.py")
def test_lane_constants_match_measurement():
    res = json.loads(LANE_JSON.read_text())["results"]
    best = {}
    for r in res:
        if r["info"].get("W") == 16 or r["info"].get("P") == 8:
            key = r["name"].replace("_booth", "")
            best[key] = min(best.get(key, 1e18), r["tr_per_wpc"])
    m = {"nvfp4": "nvfp4", "ecsq": "ecsq", "sq": "sq6", "sq4": "sq4", "vq4": "vq_b4", "vq6": "vq_b6",
         "vq8": "vq_b8", "mac_int8": "mac_int8"}
    for k, j in m.items():
        assert abs(LANE_TR[k]["tr_wpc"] - best[j]) <= 1, (k, LANE_TR[k], best[j])


def test_cli_default_unchanged(capsys):
    from opentalas.cli import main
    main(["estimate", "--config", str(CFG / "llama-3.2-1b.json"), "--nodes", "N6"])
    out = capsys.readouterr().out
    assert "tr/param" in out and "stream-ROM" not in out
    main(["estimate", "--config", str(CFG / "llama-3.2-1b.json"), "--nodes", "N6", "--arch", "stream-rom",
          "--bpw", "2.5", "--tps", "150", "--kv", "lpddr", "--kv-bits", "8", "--cell", "onehot", "--corner", "pess"])
    assert "stream-ROM" in capsys.readouterr().out


def test_sky130_measured_cells():
    """Measured SKY130 via-programmed cells (research/circuit): fit, ordering and the one-hot verdict."""
    c = rom.calibration_check()
    m = c["sky130_measured"]
    assert abs(m["s2_m1"]["um2"] - 0.483) < 0.005 and 3.0 < c["sky130_binary_gu"] < 3.2
    for k, v in m.items():                      # h=1.5, t_over=1 fit (L=1 m1 / L=2 lim2); S=3 lim2 is the outlier
        assert abs(v["gu"] / v["fit_gu"] - 1) < {"s3_lim2": 0.3, "s8_lim24": 0.1}.get(k, 0.04), k
    # measured binary cell lies between the opt and central corners at 130nm
    assert rom.cell_gu(2, "opt", "130nm") < m["s2_m1"]["gu"] < rom.cell_gu(2, "central", "130nm")
    # our ternary cell is ~3x smaller than Ankhdjet's as-built 2.21 um^2 cell
    assert c["sky130_ternary_vs_ankhdjet"] < 0.35
    # one layer of select lines: b=2 is break-even, b=3 loses to binary; two layers: b=2,3 win by 1.2-1.35x
    b = m["s2_m1"]["um2_per_bit"]
    assert 0.95 < b / m["s4_m1"]["um2_per_bit"] < 1.1 and b / m["s8_m1"]["um2_per_bit"] < 0.85
    assert 1.25 < b / m["s4_lim2"]["um2_per_bit"] < 1.45 and 1.15 < b / m["s8_lim2"]["um2_per_bit"] < 1.3
    t1 = {bb: g for _, bb, g in rom.onehot_table("sky130_1l", "130nm", 6)}
    t2 = {bb: g for _, bb, g in rom.onehot_table("sky130_2l", "130nm", 6)}
    assert t1[2] >= t1[1] * 0.98 and t1[3] > t1[1]
    assert min(t2[2], t2[3]) < t2[1] / 1.15 and t2[5] > t2[1]


S8 = CFG / "llama-3.1-8b.json"


def test_embed_default_is_8_bits_and_overridable():
    """Review C2: the estimator defaults the embedding/LM head to 8 bits, as in the quality study."""
    spec = load_hf_config(S8)
    assert StreamROMConfig().embed_bpw == 8.0
    kw = dict(tps=150, kv="lpddr", kv_bits=8, ctx=4096, lane="ecsq")
    r8 = stream_rom(spec, "N6", StreamROMConfig(bpw=2.78, **kw), max_die=858)
    assert r8["embed_bpw"] == 8.0 and abs(r8["all_in_bpw"] - 3.46) < 0.01
    assert abs(r8["total_mm2"] - 536) < 3 and abs(r8["unit_usd"] - 310) < 3          # review C2 re-check
    r_old = stream_rom(spec, "N6", StreamROMConfig(bpw=2.78, embed_bpw=None, **kw), max_die=858)   # None = old default
    assert r_old["embed_bpw"] == 2.78 and abs(r_old["total_mm2"] - 433) < 3 and r_old["total_mm2"] < r8["total_mm2"]


def test_cli_embed_bpw_default_and_override(capsys):
    from opentalas.cli import main
    base = ["estimate", "--config", str(S8), "--nodes", "N6", "--arch", "stream-rom", "--bpw", "2.78", "--tps", "150",
            "--kv", "lpddr", "--kv-bits", "8", "--context", "4096", "--lane", "ecsq", "--max-die", "858"]
    main(base)
    out = capsys.readouterr().out
    assert "embed 8;" in out and "all-in 3.46" in out and "volume sweep" in out and "engineering NRE" in out
    main(base + ["--embed-bpw", "2.78"])
    assert "embed 2.78;" in capsys.readouterr().out


def test_taalas_check_every_corner():
    """Central is consistent with HC1 (815 mm2) under some assumed context/KV; the SKY130 corners are not."""
    from opentalas.arch.stream_rom import taalas_corner_check, taalas_range, format_taalas_check, HC1
    rows = taalas_corner_check(load_hf_config(S8))
    rng = taalas_range(rows)
    assert set(rng) == set(rom.CORNERS)
    c = rng["central"]
    assert c["contains_815"] and 580 < c["lo"] < 650 and 950 < c["hi"] < 1100
    # flat periphery reproduces the review's numbers: central 4K fp16 = 769 mm2, sky130 = 497 mm2
    pick = lambda corner: next(r for r in rows if r["corner"] == corner and r["ctx"] == 4096 and r["kv_bits"] == 16)
    assert abs(pick("central")["flat_mm2"] - 769) < 3
    assert abs(pick("sky130_2l")["flat_mm2"] - 497) < 5 and abs(pick("sky130_1l")["flat_mm2"] - 497) < 5
    for k in ("sky130_1l", "sky130_2l"):
        assert not rng[k]["contains_815"] and rng[k]["hi"] < HC1["mm2"]                  # inconsistent with the anchor
    assert "Consistent with (not validated" in format_taalas_check(rows)


def test_readout_grows_with_throughput():
    """M1: 150 tok/s is calibrated to the flat factor; 17k tok/s pays for ~480 Tbit/s of readout."""
    spec = load_hf_config(S8)
    kw = dict(bpw=3.6, embed_bpw=3.6, kv="sram", kv_bits=16, ctx=4096, lane="sq")
    r150 = stream_rom(spec, "N6", StreamROMConfig(tps=150, **kw), max_die=858)
    r17k = stream_rom(spec, "N6", StreamROMConfig(tps=17000, **kw), max_die=858)
    flat = stream_rom(spec, "N6", StreamROMConfig(tps=17000, readout_ref_tps=17000, **kw), max_die=858)
    assert r150["readout_mm2"] == 0.0 and r150["readout_scale"] == 1.0
    assert r17k["readout_mm2"] > 10 and r17k["total_mm2"] > flat["total_mm2"] + 10
    assert 400 < r17k["rom_read_tbps"] < 520
    assert r17k["rom_read_tbps"] / r150["rom_read_tbps"] == pytest.approx(17000 / 150, rel=1e-6)
    a = lambda t: stream_rom(spec, "N6", StreamROMConfig(tps=t, **kw), max_die=858)["total_mm2"]
    assert a(150) < a(2000) < a(17000)


def test_cost_split_and_power():
    spec = load_hf_config(S8)
    r = stream_rom(spec, "N6", StreamROMConfig(bpw=2.78, tps=150, kv="lpddr", kv_bits=8, ctx=4096, lane="ecsq"), max_die=858)
    assert r["unit_usd_no_nre"] < r["unit_usd"] < r["unit_usd_all"]
    v = 100000
    assert r["unit_usd"] == pytest.approx(r["unit_usd_no_nre"] + r["mask_nre_usd"] / v)
    assert r["unit_usd_all"] == pytest.approx(r["unit_usd"] + r["eng_nre_usd"] / v)
    r2 = stream_rom(spec, "N6", StreamROMConfig(bpw=2.78, tps=150, kv="lpddr", kv_bits=8, ctx=4096, lane="ecsq",
                                                eng_nre_usd=1e6), max_die=858)
    assert r2["eng_nre_usd"] == 1e6 and r2["unit_usd_all"] < r["unit_usd_all"]
    from opentalas.arch.stream_rom import volume_sweep
    sw = volume_sweep(r)
    assert [x["volume"] for x in sw] == [10_000, 100_000, 1_000_000]
    assert sw[0]["with_all"] > sw[1]["with_all"] > sw[2]["with_all"] > sw[2]["no_nre"]
    p = r["power"]
    assert p["total_w"] == pytest.approx(sum(v for k, v in p.items() if k != "total_w"))
    assert 1 < p["total_w"] < 30 and r["j_per_token"] == pytest.approx(p["total_w"] / 150)
    t = stream_rom(spec, "N6", StreamROMConfig(bpw=3.6, embed_bpw=3.6, tps=17000, kv="sram", kv_bits=16, ctx=4096, lane="sq"),
                   max_die=858)
    assert 30 < t["power"]["total_w"] < 300 and t["j_per_token"] < r["j_per_token"]   # faster = fewer J/token (leakage)
