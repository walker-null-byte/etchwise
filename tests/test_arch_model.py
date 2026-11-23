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
