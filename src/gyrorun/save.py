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
    # traces over the last 20%, capped at its last 20 writes (user, 2026-12-02:
    # a GS2 tail can hold ~200); time-averaging would drop phase and history.
    # A nonlinear run's tail is too large, so it keeps the default average
    linear = not scan.base_pyro.numerics.nonlinear
    scan.load_gk_output(
        load_tearing_parameter=tearing,
        time_mode="tail" if linear else "average",
        tail_max_points=20,
    )
    # lossless; runs are NaN-padded to the longest theta and time grids
    encoding = {name: {"zlib": True, "complevel": 4} for name in scan.gk_output.data.data_vars}
    scan.gk_output.to_netcdf(Path(scan_dir) / "pyroscan.nc", encoding=encoding)


if __name__ == "__main__":
    save(sys.argv[1], tearing="--tearing" in sys.argv[2:])
