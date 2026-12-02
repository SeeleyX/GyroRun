"""Write a scan's output to pyroscan.nc: python -m gyrorun.save <scan_dir> [--tearing]"""
import json
import sys
from pathlib import Path
from pyrokinetics import PyroScan, PyroHypercube


def save(scan_dir, tearing=False):
    json_file = Path(scan_dir) / "pyroscan.json"
    cls = PyroHypercube if "sample_names" in json.loads(json_file.read_text()) else PyroScan
    scan = cls(pyroscan_json=json_file, load_base_pyro=True)
    # pyroscan.nc is the raw output: a linear run keeps its complex fields and
    # traces over the last 20% (time-averaging would drop phase and history);
    # a nonlinear run's full tail is too large, so it keeps the default average
    linear = not scan.base_pyro.numerics.nonlinear
    scan.load_gk_output(load_tearing_parameter=tearing, time_mode="tail" if linear else "average")
    scan.gk_output.to_netcdf(Path(scan_dir) / "pyroscan.nc")


if __name__ == "__main__":
    save(sys.argv[1], tearing="--tearing" in sys.argv[2:])
