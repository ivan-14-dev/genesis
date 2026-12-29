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
    assert "GPU backend" in adv["why"]
    assert not a.advise(10 << 30)["fits"]


def test_system_changes_are_refused_without_agreement(tmp_path):
    a = ResourceAgent(root=_machine(tmp_path), run=_gpu_run, disk_paths=())
    r = a.handle({"cmd": "set", "target": "gpu power limit", "value": 450})
    assert not r["ok"] and r["refused"] and "agreement" in r["why"]
    b = ResourceAgent(root=_machine(tmp_path), run=_gpu_run, disk_paths=(), allow_system_changes=True)
    r = b.handle({"cmd": "set", "target": "fan"})
    assert not r["ok"] and r["recorded"]
    assert a.handle({"cmd": "nope"})["ok"] is False


def test_the_training_guard_reads_through_the_agent(tmp_path):
    a = ResourceAgent(root=_machine(tmp_path, free_kb=800_000), run=lambda args: None, disk_paths=())
    g = G.Guard(reader=a.reading, sleep=lambda s: None)
    st = {"batch": 8, "max_batch": 8, "threads": 4, "max_threads": 4}
    assert g.watch(st)["level"] == "tight" and st["batch"] == 4
    assert G.Guard().reader.__self__.__class__ is ResourceAgent
