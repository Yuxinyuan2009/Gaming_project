"""Record training budgets, diagnostics and selected checkpoints."""
import json
from pathlib import Path
import re
import torch


def main():
    runs = Path("runs")
    checkpoints = {}
    for name in ("A","C","D","D-mse","E","E.best"):
        path = runs / f"{name}.pt"
        data = torch.load(path,map_location="cpu",weights_only=True)
        checkpoints[name] = {key: data[key] for key in ("games","variant","value_loss","seed","diagnostics")}
        checkpoints[name]["snapshots"] = len(data["snapshots"])
        if data["best"] != float("-inf"):
            checkpoints[name]["internal_validation_net"] = data["best"]
    benchmarks = {}
    for path in sorted(runs.glob("bench-*.log")):
        text = path.read_text()
        speed = re.findall(r"^\d+ rooms/s ([\d.]+)",text,re.M)
        process = re.search(r"peak_kib=(\d+) elapsed=([\d.]+) cpu=(\d+)%",text)
        if speed and process:
            benchmarks[path.stem] = dict(rooms_per_second=float(speed[-1]), peak_kib=int(process[1]),
                                         elapsed=float(process[2]), cpu_percent=int(process[3]))
    data = dict(base_commit="8d0aa39", checkpoints=checkpoints, throughput=benchmarks)
    (runs / "training.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
