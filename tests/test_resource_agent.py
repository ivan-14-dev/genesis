import json
import os

from genesis.resource_agent import ResourceAgent
from genesis.nn import guard as G


def _write(root, rel, text):
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as fh:
        fh.write(text)


def _machine(tmp_path, free_kb=4_000_000, load="1.00", temp="55000", battery=None):
    root = str(tmp_path)
    _write(root, "proc/meminfo", f"MemTotal:       8000000 kB\nMemFree:  100000 kB\nMemAvailable:   {free_kb} kB\n"
                                 "SwapTotal: 0 kB\nSwapFree: 0 kB\n")
    _write(root, "proc/loadavg", f"{load} 0.80 0.70 1/200 1234\n")
    _write(root, "proc/stat", "cpu  100 0 100 800 0 0 0 0 0 0\n")
    _write(root, "sys/devices/system/cpu/online", "0-7\n")
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "2400000\n")
    _write(root, "proc/diskstats", "   8       0 sda 1000 0 0 0 500 0 0 0 0 300 0 0 0 0 0 0 0\n")
    _write(root, "sys/class/thermal/thermal_zone0/temp", temp + "\n")
    if battery is not None:
        _write(root, "sys/class/power_supply/BAT0/type", "Battery\n")
        _write(root, "sys/class/power_supply/BAT0/capacity", f"{battery}\n")
        _write(root, "sys/class/power_supply/BAT0/status", "Discharging\n")
    return root


def _gpu_run(args):
    if args[0] == "nvidia-smi":
        return "NVIDIA RTX 4090, 24564, 1024, 5, 41\n"
    if args[0] == "smartctl":
        return "SMART overall-health self-assessment test result: PASSED\n"
    return None


def test_inventory_on_simulated_hardware(tmp_path):
    a = ResourceAgent(root=_machine(tmp_path, battery=80), run=_gpu_run, disk_paths=("/",))
    inv = a.inventory()
    assert all(inv[k]["found"] for k in ("memory", "processor", "disks", "graphics cards", "temperature", "battery"))
    st = a.status()
    assert st["processor"]["cores"] == 8 and st["processor"]["mhz"] == 2400
    assert st["graphics cards"]["cards"][0]["name"] == "NVIDIA RTX 4090"
    assert st["graphics cards"]["cards"][0]["memory_total_mib"] == 24564
    assert st["disks"]["health"] == {"found": True, "device": "sda", "ok": True}
    assert st["temperature"]["max_c"] == 55.0


def test_missing_hardware_is_reported_with_a_reason(tmp_path):
    root = str(tmp_path)
    _write(root, "proc/meminfo", "MemTotal: 1000 kB\nMemAvailable: 500 kB\n")
    a = ResourceAgent(root=root, run=lambda args: None, disk_paths=())
    inv = a.inventory()
    assert inv["memory"]["found"]
    for k in ("graphics cards", "temperature", "battery", "disks"):
        assert not inv[k]["found"] and inv[k]["why"]


def test_levels_from_memory_load_heat_and_battery(tmp_path):
    def level(**kw):
        a = ResourceAgent(root=_machine(tmp_path / str(len(os.listdir(tmp_path))), **kw), run=lambda args: None,
                          disk_paths=())
        return a.level(a.reading())
    assert level() == "ok"
    assert level(free_kb=800_000) == "tight"
    assert level(free_kb=200_000) == "critical"
    assert level(load="20.0") == "tight"
    assert level(temp="95000") == "tight"
    assert level(battery=10) == "tight"


def test_advice_keeps_the_work_on_what_genesis_can_use(tmp_path):
    a = ResourceAgent(root=_machine(tmp_path), run=_gpu_run, disk_paths=())
    adv = a.handle({"cmd": "advise", "need_bytes": 1 << 30})
    assert adv["ok"] and adv["device"] == "cpu" and adv["fits"] and adv["threads"] == 8
    assert "libraries" in adv["why"]  # a card is there, but no CUDA or ROCm libraries on the test machine
    assert not a.advise(10 << 30)["fits"]


def _settable(tmp_path):
    root = _machine(tmp_path)
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "powersave\n")
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors", "performance powersave\n")
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq", "2400000\n")
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq", "800000\n")
    _write(root, "sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "3600000\n")
    _write(root, "proc/sys/vm/swappiness", "60\n")
    _write(root, "sys/block/sda/queue/read_ahead_kb", "128\n")
    _write(root, "sys/block/sda/queue/max_hw_sectors_kb", "2048\n")
    return root


class FakeNvidia:
    def __init__(self):
        self.limit = 300.0

    def __call__(self, args):
        if args[0] != "nvidia-smi":
            return None
        if args[1] == "-pl":
            self.limit = float(args[2])
            return "ok"
        if "power.limit" in args[1]:
            return f"{self.limit}, 150.0, 450.0\n"
        return "NVIDIA RTX 4090, 24564, 1024, 5, 41\n"


def test_settings_are_off_by_default_and_need_admin(tmp_path):
    root = _settable(tmp_path)
    a = ResourceAgent(root=root, run=FakeNvidia(), disk_paths=(), is_admin=lambda: True)
    r = a.handle({"cmd": "set", "target": "swappiness", "value": 10})
    assert not r["ok"] and r["refused"] and "owner" in r["why"]
    b = ResourceAgent(root=root, run=FakeNvidia(), disk_paths=(), allow_system_changes=True, is_admin=lambda: False)
    assert "administrator" in b.handle({"cmd": "set", "target": "swappiness", "value": 10})["why"]
    assert open(os.path.join(root, "proc/sys/vm/swappiness")).read().strip() == "60"


def test_genesis_finds_the_settings_and_the_hardware_limits(tmp_path):
    root = _settable(tmp_path)
    a = ResourceAgent(root=root, run=FakeNvidia(), disk_paths=(), allow_system_changes=True, is_admin=lambda: True)
    st = a.settings()
    assert set(st) == {"cpu0 governor", "cpu0 max frequency", "swappiness", "gpu power limit", "sda read-ahead"}
    assert st["cpu0 max frequency"]["limits"] == {"min": 800000, "max": 3600000}
    assert st["sda read-ahead"]["limits"] == {"min": 0, "max": 2048}
    assert st["gpu power limit"]["limits"] == {"min": 150.0, "max": 450.0}
    assert "not a setting" in a.set("fan speed", 100)["why"]
    assert "outside" in a.set("cpu0 max frequency", 5000000)["why"]
    assert "not one of" in a.set("cpu0 governor", "overclock")["why"]
    assert "outside" in a.set("gpu power limit", 900)["why"]
    props = {p["target"]: p["to"] for p in a.proposals("speed")}
    assert props == {"cpu0 governor": "performance", "cpu0 max frequency": 3600000, "swappiness": 10,
                     "gpu power limit": 450.0, "sda read-ahead": 1024}


def test_genesis_keeps_only_the_changes_that_help(tmp_path):
    root = _settable(tmp_path)
    nv = FakeNvidia()
    a = ResourceAgent(root=root, run=nv, disk_paths=(), allow_system_changes=True, is_admin=lambda: True)

    def measure():  # the work runs faster with a higher power limit, and nothing else changes it
        return 1.0 - nv.limit / 1000

    res = {r["target"]: r["kept"] for r in a.tune("speed", measure)}
    assert res["gpu power limit"] is True and res["swappiness"] is False
    assert nv.limit == 450.0 and a.settings()["swappiness"]["value"] == 60
    assert [c["target"] for c in a.changes] == ["gpu power limit"]


def test_change_is_journaled_and_reverted(tmp_path):
    root = _settable(tmp_path)
    nv = FakeNvidia()
    journal = str(tmp_path / "journal.jsonl")
    a = ResourceAgent(root=root, run=nv, disk_paths=(), allow_system_changes=True, is_admin=lambda: True,
                      journal=journal)
    assert a.handle({"cmd": "set", "target": "cpu0 governor", "value": "performance", "reason": "training"})["ok"]
    assert a.set("swappiness", 10) == {"ok": True, "target": "swappiness", "before": 60, "after": 10}
    assert a.set("gpu power limit", 400.0)["ok"] and nv.limit == 400.0
    assert a.set("sda read-ahead", 1024)["ok"]
    assert a.handle({"cmd": "revert"})["reverted"] == ["sda read-ahead", "gpu power limit", "swappiness",
                                                       "cpu0 governor"]
    assert {k: v["value"] for k, v in a.settings().items()} == {
        "cpu0 governor": "powersave", "cpu0 max frequency": 2400000, "swappiness": 60, "gpu power limit": 300.0,
        "sda read-ahead": 128}
    lines = [json.loads(x) for x in open(journal)]
    assert [x["event"] for x in lines] == ["set"] * 4 + ["reverted"] * 4


def test_unstable_machine_puts_the_old_values_back(tmp_path):
    root = _settable(tmp_path)
    now = [1000.0]
    a = ResourceAgent(root=root, run=FakeNvidia(), disk_paths=(), allow_system_changes=True, is_admin=lambda: True,
                      clock=lambda: now[0], settle=60)
    assert a.set("swappiness", 0)["ok"]
    assert a.check()["reverted"] == []
    _write(root, "sys/class/thermal/thermal_zone0/temp", "97000\n")  # the card or processor overheats
    now[0] += 10
    assert a.check()["reverted"] == ["swappiness"]
    assert a.settings()["swappiness"]["value"] == 60


def test_the_training_guard_reads_through_the_agent(tmp_path):
    a = ResourceAgent(root=_machine(tmp_path, free_kb=800_000), run=lambda args: None, disk_paths=())
    g = G.Guard(reader=a.reading, sleep=lambda s: None)
    st = {"batch": 8, "max_batch": 8, "threads": 4, "max_threads": 4}
    assert g.watch(st)["level"] == "tight" and st["batch"] == 4
    assert G.Guard().reader.__self__.__class__ is ResourceAgent


def test_owner_switch_is_off_by_default_and_set_per_machine(tmp_path, monkeypatch):
    root = _settable(tmp_path)
    monkeypatch.delenv("GENESIS_ALLOW_HARDWARE_CHANGES", raising=False)
    assert ResourceAgent(root=root, run=FakeNvidia(), disk_paths=()).allow_system_changes is False
    monkeypatch.setenv("GENESIS_ALLOW_HARDWARE_CHANGES", "1")
    assert ResourceAgent(root=root, run=FakeNvidia(), disk_paths=()).allow_system_changes is True
