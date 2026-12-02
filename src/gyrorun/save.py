"""Write a scan's output to pyroscan.nc: python -m gyrorun.save <scan_dir> [--tearing]"""
import json
import sys
from pathlib import Path
from pyrokinetics import PyroScan, PyroHypercube


def save(scan_dir, tearing=False):
    json_file = Path(scan_dir) / "pyroscan.json"
    cls = PyroHypercube if "sample_names" in json.loads(json_file.read_text()) else PyroScan
    scan = cls(pyroscan_json=json_file, load_base_pyro=True)
    # pyro's linear default: eigenvalues averaged over the last 20%, fields and
    # eigenfunctions the final time slice, complex (user, 2026-12-02)
    scan.load_gk_output(load_tearing_parameter=tearing)
    # lossless; runs are NaN-padded to the longest theta grid
    encoding = {name: {"zlib": True, "complevel": 4} for name in scan.gk_output.data.data_vars}
    scan.gk_output.to_netcdf(Path(scan_dir) / "pyroscan.nc", encoding=encoding)


if __name__ == "__main__":
    save(sys.argv[1], tearing="--tearing" in sys.argv[2:])
