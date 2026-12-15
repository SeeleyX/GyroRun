# tests/test_builder.py
import json
import re
import os
from pathlib import Path

import f90nml
import numpy as np
import pytest
from pyrokinetics import Pyro, PyroScan, template_dir
from gyrorun.builder import create_scan, execute_scan
from gyrorun.run_scan import main

BASE = str(template_dir / "input.cgyro")
SLURM = {"partition": "p", "account": "a", "time_limit": "00:10:00", "run_command": "srun code"}


def test_scan_is_outer_product(tmp_path):
    scan = {
        "scan": [
            {"parameter": "ky", "values": [0.1, 0.2]},
            {"parameter": "shat", "attr": "local_geometry", "location": ["shat"], "values": [1.0, 2.0]},
        ]
    }
    jobs = execute_scan(BASE, scan, SLURM, output_dir_base=str(tmp_path / "s"), dry_run=True)

    assert len(jobs["run_dirs"]) == 4
    assert all(os.path.exists(os.path.join(d, "input.cgyro")) for d in jobs["run_dirs"])
    assert len((tmp_path / "s" / "runs.txt").read_text().splitlines()) == 4
    array = (tmp_path / "s" / "slurm_array.sh").read_text()
    assert "--array=0-3%" in array and "srun code" in array
    assert "-m gyrorun.save" in (tmp_path / "s" / "slurm_save.sh").read_text()


def test_cube_samples_within_range_and_seeded(tmp_path):
    cube = {
        "cube": [
            {"n_samples": 5},
            {"parameter": "ky", "values": [0.1, 1.0]},
            {"parameter": "shat", "attr": "local_geometry", "location": ["shat"], "values": [0.5, 3.0]},
            {"flags": [{"seed": 0}]},
        ]
    }
    dirs = create_scan(BASE, cube, output_dir_base=str(tmp_path / "a"))
    create_scan(BASE, cube, output_dir_base=str(tmp_path / "b"))

    assert [Path(d).name for d in dirs] == [f"sample_{i:04d}" for i in range(5)]
    for d in dirs:
        a = Pyro(gk_file=Path(d) / "input.cgyro")
        b = Pyro(gk_file=tmp_path / "b" / Path(d).name / "input.cgyro")
        ky, shat = a.numerics.ky.m, a.local_geometry.shat.m
        assert 0.1 <= ky <= 1.0 and 0.5 <= shat <= 3.0
        assert np.isclose(ky, b.numerics.ky.m) and np.isclose(shat, b.local_geometry.shat.m)


def test_cube_log_scale_is_uniform_per_decade(tmp_path):
    cube = {
        "cube": [
            {"n_samples": 20},
            {"parameter": "ky", "values": [0.01, 1.0], "scale": "log"},
            {"parameter": "shat", "attr": "local_geometry", "location": ["shat"], "values": [0.5, 3.0]},
            {"flags": [{"seed": 0}]},
        ]
    }
    dirs = create_scan(BASE, cube, output_dir_base=str(tmp_path / "a"))
    ky = np.array([Pyro(gk_file=Path(d) / "input.cgyro").numerics.ky.m for d in dirs])

    # a Latin hypercube in log(ky): exactly one sample per 1/20th of the two decades
    assert sorted(np.floor((np.log10(ky) + 2) / 2 * 20).astype(int)) == list(range(20))
    with pytest.raises(ValueError, match="above zero"):
        create_scan(BASE, {"cube": [{"n_samples": 2}, {"parameter": "ky", "values": [0.0, 1.0], "scale": "log"}]},
                    output_dir_base=str(tmp_path / "b"))


def test_example_pyrocube_builds(tmp_path):
    example = Path(__file__).parents[1] / "examples" / "pyrocube.yaml"
    config = tmp_path / "pyrocube.yaml"
    text = example.read_text().replace("../tests/data", str(example.parents[1] / "tests" / "data"))
    config.write_text(text.replace("../scans", "scans"))

    main([str(config)])

    scan_dir = tmp_path / "scans" / "CGYRO" / "Runs" / "pyrocube_example" / "CGYRO_test" / "ky_shat_n20"
    assert len((scan_dir / "runs.txt").read_text().splitlines()) == 20
    assert (scan_dir / "pyroscan.json").exists()
    manifest = json.loads((scan_dir / "manifest.json").read_text())
    assert manifest["dry_run"] is True and manifest["units"] == "tglf"


def bases_from_one_pyro(tmp_path):
    """One pyro template written as the three codes a YAML might target."""
    pyro = Pyro(gk_file=BASE)
    for code, name in [("GFTM", "input.gftm"), ("CGYRO", "input.cgyro"), ("GS2", "input.gs2")]:
        pyro.write_gk_file(tmp_path / code / name, gk_code=code)
        yield tmp_path / code / name


def test_units_give_same_physical_ky_in_every_code(tmp_path):
    scan = {"scan": [{"parameter": "ky", "values": [0.1, 0.3]}, {"units": "tglf"}]}
    for base in list(bases_from_one_pyro(tmp_path)):
        dirs = create_scan(str(base), scan, output_dir_base=str(base.parent / "scan"))
        deck = {"input.gftm": "input.gftm", "input.cgyro": "input.cgyro", "input.gs2": "input.in"}[base.name]
        decks = [Path(d) / deck for d in dirs]  # fails on pyro's old input.GFTM
        kys = sorted((p := Pyro(gk_file=f)).numerics.ky.to(p.norms.tglf).m for f in decks)
        assert np.allclose(kys, [0.1, 0.3]), (base.name, kys)


def test_cube_with_units_samples_within_converted_range(tmp_path):
    cube = {
        "cube": [
            {"n_samples": 5},
            {"parameter": "ky", "values": [0.1, 1.0]},
            {"parameter": "shat", "attr": "local_geometry", "location": ["shat"], "values": [0.5, 3.0]},
            {"flags": [{"seed": 0}]},
            {"units": "gs2"},
        ]
    }
    for d in create_scan(BASE, cube, output_dir_base=str(tmp_path / "c")):
        p = Pyro(gk_file=Path(d) / "input.cgyro")
        assert 0.1 <= p.numerics.ky.to(p.norms.gs2).m <= 1.0
        assert 0.5 <= p.local_geometry.shat.m <= 3.0


def test_omitted_units_take_the_base_inputs_own(tmp_path):
    # today's behaviour: plain floats get the base deck's units, so the same
    # YAML means a different physical ky per code
    base = [b for b in bases_from_one_pyro(tmp_path) if b.name == "input.gs2"][0]
    scan = {"scan": [{"parameter": "ky", "values": [0.1]}]}
    (d,) = create_scan(str(base), scan, output_dir_base=str(tmp_path / "s"))
    p = Pyro(gk_file=Path(d) / "input.in")
    assert np.isclose(p.numerics.ky.to(p.norms.gs2).m, 0.1)
    assert not np.isclose(p.numerics.ky.to(p.norms.tglf).m, 0.1)


def test_unknown_convention_fails_loudly(tmp_path):
    scan = {"scan": [{"parameter": "ky", "values": [0.1]}, {"units": "tglff"}]}
    with pytest.raises(ValueError, match="tglff"):
        create_scan(BASE, scan, output_dir_base=str(tmp_path / "s"))


def test_qos_line_only_when_given(tmp_path):
    scan = {"scan": [{"parameter": "ky", "values": [0.1]}]}
    execute_scan(BASE, scan, {**SLURM, "qos": "normal"}, output_dir_base=str(tmp_path / "q"))
    execute_scan(BASE, scan, SLURM, output_dir_base=str(tmp_path / "n"))
    for script in ["slurm_array.sh", "slurm_save.sh"]:
        assert "#SBATCH --qos=normal" in (tmp_path / "q" / script).read_text()
        assert "--qos" not in (tmp_path / "n" / script).read_text()


def gs2_template_tree(tmp_path, n=3):
    """A small per-case GS2 database: n runs, ky varied."""
    pyro = Pyro(gk_file=BASE)
    pyro.convert_gk_code("GS2")
    root = tmp_path / "db"
    for i in range(n):
        pyro.write_gk_file(root / f"case_{i}" / "gs2.in", gk_code="GS2")
    return root


def deck_text(d):
    return (Path(d) / "input.gftm").read_text()


def test_gk_code_and_code_flags_written_to_deck(tmp_path):
    gs2 = tmp_path / "gs2" / "gs2.in"
    Pyro(gk_file=BASE).write_gk_file(gs2, gk_code="GS2")
    scan = {"scan": [{"parameter": "ky", "values": [0.1, 0.3]}, {"units": "tglf"},
                     {"gk_code": "GFTM"}, {"code_flags": {"WIDTH": 0.6, "FILTER": 0.5}}]}
    dirs = create_scan(str(gs2), scan, output_dir_base=str(tmp_path / "s"))
    assert len(dirs) == 2
    for d in dirs:
        text = deck_text(d)
        assert re.search(r"^WIDTH\s*=\s*0\.6", text, re.M)
        assert re.search(r"^FILTER\s*=\s*0\.5", text, re.M)


def test_from_directory_cube_converts_and_sets_flags(tmp_path):
    root = gs2_template_tree(tmp_path)
    cube = {"cube": [
        {"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"], "gk_code": "GS2"}},
        {"gk_code": "GFTM"}, {"code_flags": {"WIDTH": 0.6, "FILTER": 0.5}},
    ]}
    dirs = create_scan(None, cube, output_dir_base=str(tmp_path / "out"))
    assert sorted(Path(d).name for d in dirs) == ["case_0", "case_1", "case_2"]
    assert not list((root).rglob("input.gftm")), "source database must be untouched"
    for d in dirs:
        assert re.search(r"^FILTER\s*=\s*0\.5", deck_text(d), re.M)


def test_leaf_follows_converted_code_and_manifest_records_flags(tmp_path):
    gs2 = tmp_path / "in" / "gs2.in"
    Pyro(gk_file=BASE).write_gk_file(gs2, gk_code="GS2")
    config = tmp_path / "c.yaml"
    config.write_text(f"""
paths: {{base_input: {gs2}, output_dir_base: {tmp_path / 'o'}}}
slurm: {{partition: p, account: a, time_limit: "00:10:00", run_command: srun x}}
run: {{dry_run: true, scan_name: proj, case: M1, gk_code: GFTM}}
scans:
  - name: leaf
    scan:
      - parameter: ky
        values: [0.1, 0.3]
      - units: tglf
      - code_flags: {{WIDTH: 0.6, FILTER: 0.5}}
""")
    main([str(config)])
    leaf = tmp_path / "o" / "GFTM" / "Runs" / "proj" / "M1" / "leaf"
    manifest = json.loads((leaf / "manifest.json").read_text())
    assert manifest["code_flags"] == {"WIDTH": 0.6, "FILTER": 0.5} and manifest["gk_code"] == "GFTM"
    assert len(list(leaf.glob("*/input.gftm"))) == 2


def test_parameter_units_override_the_scans(tmp_path):
    # ky in pyrokinetics units, shat plain (the base input's own): what a scan
    # whose json records ky as 1/rhoref_pyro and beta in the base's units needs
    base = [b for b in bases_from_one_pyro(tmp_path) if b.name == "input.gs2"][0]
    scan = {"scan": [{"units": "tglf"}, {"parameter": "ky", "values": [0.1]},
                     {"parameter": "shat", "attr": "local_geometry", "location": ["shat"], "units": None, "values": [1.7]}]}
    (d,) = create_scan(str(base), scan, output_dir_base=str(tmp_path / "s"))
    p = Pyro(gk_file=Path(d) / "input.in")
    assert np.isclose(p.numerics.ky.to(p.norms.tglf).m, 0.1)
    assert np.isclose(p.local_geometry.shat.m, 1.7)


def test_value_fmt_sets_run_directory_names(tmp_path):
    scan = {"scan": [{"parameter": "ky", "values": [0.1, 0.3]}, {"units": "tglf"}, {"value_fmt": ".3f"}]}
    dirs = create_scan(BASE, scan, output_dir_base=str(tmp_path / "s"))
    assert all(re.fullmatch(r"ky_0\.\d{3}", Path(d).name) for d in dirs)


def test_code_flags_per_sample_sets_each_decks_own_value(tmp_path):
    root = gs2_template_tree(tmp_path)
    table = tmp_path / "w.json"
    table.write_text(json.dumps({f"case_{i}": {"WIDTH": 1.0 + i, "NBASIS_MAX": 59} for i in range(3)}))
    cube = {"cube": [
        {"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"], "gk_code": "GS2"}},
        {"gk_code": "GFTM"}, {"code_flags": {"WIDTH": 0.6, "FILTER": 0.5}},
        {"code_flags_per_sample": str(table)},
    ]}
    dirs = create_scan(None, cube, output_dir_base=str(tmp_path / "out"))
    for d in dirs:
        i = int(Path(d).name.split("_")[1])
        text = deck_text(d)
        assert re.search(rf"^WIDTH\s*=\s*{1.0 + i}\b", text, re.M)
        assert re.search(r"^NBASIS_MAX\s*=\s*59", text, re.M)
        assert re.search(r"^FILTER\s*=\s*0\.5", text, re.M)


def test_code_flags_per_sample_refuses_a_mismatched_table(tmp_path):
    root = gs2_template_tree(tmp_path)
    table = tmp_path / "w.json"
    table.write_text(json.dumps({"case_0": {"WIDTH": 1.0}}))
    cube = {"cube": [
        {"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"], "gk_code": "GS2"}},
        {"gk_code": "GFTM"}, {"code_flags_per_sample": str(table)},
    ]}
    with pytest.raises(ValueError, match="without flags"):
        create_scan(None, cube, output_dir_base=str(tmp_path / "out"))


def test_samples_from_table_with_links_qn_and_beta_prime(tmp_path):
    table = tmp_path / "params.in"
    table.write_text("ky 0.1 0.2 0.3 0.4\nbeta 0.01 0.02 0.03 0.04\naln 1.0 2.0 3.0 4.0\nnu 0.01 0.02 0.03 0.04\n")
    base = Pyro(gk_file=template_dir / "input.gs2")
    ratio = (base.local_species["ion1"].nu / base.local_species["electron"].nu).m
    cube = {
        "cube": [
            {"samples_from": {"file": str(table), "start": 1, "stop": 4}},
            {"parameter": "ky"},
            {"parameter": "beta", "attr": "numerics", "location": ["beta"]},  # before the gradients on purpose
            {"parameter": "electron_dens_gradient", "column": "aln", "link": {"species": ["ion1"]}},
            {"parameter": "electron_nu", "column": "nu", "attr": "local_species", "location": ["electron", "nu"],
             "link": {"species": ["ion1"], "mode": "scale"}},
            {"flags": ["enforce_consistent_beta_prime", {"enforce_quasineutrality": "electron"}]},
        ]
    }
    dirs = create_scan(str(template_dir / "input.gs2"), cube, output_dir_base=str(tmp_path / "c"))

    assert len(dirs) == 3
    for d, ky, aln, nu in zip(dirs, [0.2, 0.3, 0.4], [2.0, 3.0, 4.0], [0.02, 0.03, 0.04]):
        p = Pyro(gk_file=Path(d) / "input.in")  # pyro's default GS2 file name
        sp = p.local_species
        assert np.isclose(p.numerics.ky.m, ky)
        assert np.isclose(sp["electron"].inverse_ln.m, aln) and np.isclose(sp["ion1"].inverse_ln.m, aln)
        assert np.isclose(sp["electron"].nu.m, nu) and np.isclose((sp["ion1"].nu / sp["electron"].nu).m, ratio)
        written = p.local_geometry.beta_prime.m
        p.enforce_consistent_beta_prime()  # with this run's final gradients
        assert np.isclose(written, p.local_geometry.beta_prime.m)


def test_cube_crossed_with_ky_and_consistency_survives_reload(tmp_path):
    from pyrokinetics.pyrohypercube import PyroHypercube

    kys = [0.1, 0.5]
    cube = {
        "cube": [
            {"n_samples": 3},
            {"parameter": "beta", "attr": "numerics", "location": ["beta"], "values": [0.0, 0.1]},
            {"parameter": "electron_dens_gradient", "values": [0.0, 4.0], "link": {"species": ["ion1"]}},
            {"parameter": "electron_temp_gradient", "values": [0.0, 6.0]},
            {"cross": [{"parameter": "ky", "values": kys}]},
            {"flags": [{"seed": 3}, "enforce_consistent_beta_prime", {"enforce_quasineutrality": "electron"}]},
        ]
    }
    out = tmp_path / "x"
    dirs = create_scan(str(template_dir / "input.gs2"), cube, output_dir_base=str(out))
    assert [str(Path(d).relative_to(out)) for d in dirs] == [
        f"sample_{i:04d}/ky_{k:g}" for i in range(3) for k in kys
    ]

    loaded = PyroHypercube(pyroscan_json=out / "pyroscan.json", load_base_pyro=True)
    assert loaded.n_samples == 3 and len(loaded.pyro_dict) == 6
    assert [axis for axis, _ in loaded.axes()] == ["sample", "ky"]
    ky = loaded.parameter_dict["ky"].m  # one value per grid point, stored in pyro units
    assert len(ky) == 2 and np.isclose(ky[1] / ky[0], kys[1] / kys[0])
    beta_primes = set()
    for i, d in enumerate(dirs):
        deck = Pyro(gk_file=Path(d) / "input.in")
        got = loaded.sample_pyro(i // 2, ky=i % 2)
        assert np.isclose(got.numerics.ky.m, deck.numerics.ky.to(deck.norms.pyrokinetics, deck.norms.context).m)
        assert np.isclose(deck.numerics.ky.m, kys[i % 2])  # the deck's own (GS2) units, as given
        for sp in ("electron", "ion1"):
            assert np.isclose(got.local_species[sp].inverse_ln.m, deck.local_species[sp].inverse_ln.m)
        assert np.isclose(deck.local_species["ion1"].inverse_ln.m, deck.local_species["electron"].inverse_ln.m)
        assert np.isclose(got.local_geometry.beta_prime.m, deck.local_geometry.beta_prime.m)
        beta_primes.add(round(float(deck.local_geometry.beta_prime.m), 8))
    assert len(beta_primes) == 3  # one per drawn point, set from its beta and gradients


def test_code_flags_per_sample_reach_pyroscan_json_and_sample_pyro(tmp_path):
    from pyrokinetics.pyrohypercube import PyroHypercube

    root = gs2_template_tree(tmp_path)
    table = tmp_path / "w.json"
    table.write_text(json.dumps({f"case_{i}": {"WIDTH": 1.0 + i, "NBASIS_MAX": 59} for i in range(3)}))
    cube = {"cube": [
        {"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"], "gk_code": "GS2"}},
        {"gk_code": "GFTM"}, {"code_flags_per_sample": str(table)},
    ]}
    out = tmp_path / "out"
    dirs = create_scan(None, cube, output_dir_base=str(out))
    reloaded = PyroHypercube(pyroscan_json=out / "pyroscan.json", load_base_pyro=True)
    for d in dirs:
        i = int(Path(d).name.split("_")[1])
        data = reloaded.sample_pyro(Path(d).name).gk_input.data
        assert float(data["width"]) == 1.0 + i == float(re.search(r"^WIDTH\s*=\s*(\S+)", deck_text(d), re.M)[1])
        assert int(data["nbasis_max"]) == 59


def test_from_directory_exclude_drops_named_runs(tmp_path):
    root = gs2_template_tree(tmp_path)
    table = tmp_path / "w.json"
    table.write_text(json.dumps({f"case_{i}": {"NXGRID": 20 + i} for i in (0, 2)}))
    cube = {"cube": [
        {"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"], "gk_code": "GS2",
                            "exclude": ["case_1"]}},
        {"gk_code": "GFTM"}, {"code_flags_per_sample": str(table)},
    ]}
    dirs = create_scan(None, cube, output_dir_base=str(tmp_path / "out"))
    assert sorted(Path(d).name for d in dirs) == ["case_0", "case_2"]
    for d in dirs:
        i = int(Path(d).name.split("_")[1])
        assert re.search(rf"^NXGRID\s*=\s*{20 + i}\b", deck_text(d), re.M)
    bad = {"cube": [{"from_directory": {"root": str(root), "pattern": "case_*", "params": ["ky"],
                                        "gk_code": "GS2", "exclude": ["case_9"]}}]}
    with pytest.raises(ValueError, match="match no run"):
        create_scan(None, bad, output_dir_base=str(tmp_path / "out2"))


def gs2_template(tmp_path, bespoke):
    """pyro's bundled GS2 template; bespoke: r_geo != rmaj and deuterium the temperature reference."""
    nml = f90nml.read(template_dir / "input.gs2")
    if bespoke:
        nml["theta_grid_parameters"]["r_geo"] = 1.1 * nml["theta_grid_parameters"]["rmaj"]
        names = [nml[f"species_parameters_{i}"] for i in range(1, nml["species_knobs"]["nspec"] + 1)]
        for species in names:
            species["temp"] = 1.3 if species["z"] < 0 else 1.0
    nml.write(tmp_path / "base.in")
    return tmp_path / "base.in"


@pytest.mark.parametrize("bespoke", [True, False])
def test_own_code_units_are_the_templates_own_convention(tmp_path, bespoke):
    base = gs2_template(tmp_path, bespoke)
    assert Pyro(gk_file=base).gk_input.norm_convention == ("gs2_bespoke" if bespoke else "gs2")
    scan = {"scan": [{"parameter": "beta", "attr": "numerics", "location": ["beta"], "values": [0.15]},
                     {"units": "gs2"}, {"flags": ["enforce_consistent_beta_prime"]}]}
    (d,) = create_scan(str(base), scan, output_dir_base=str(tmp_path / "s"))
    deck = Path(d) / "input.in"
    assert f90nml.read(deck)["knobs"]["beta"] == pytest.approx(0.15, rel=1e-12)

    # beta' agrees with the beta that was written: same as pyro's own on that deck
    written = Pyro(gk_file=deck)
    beta_prime = written.local_geometry.beta_prime.m
    written.enforce_consistent_beta_prime()
    assert beta_prime == pytest.approx(written.local_geometry.beta_prime.m, rel=1e-6)

    # the saved scan reloads, in the file's own units
    loaded = PyroScan(Pyro(gk_file=base), pyroscan_json=tmp_path / "s" / "pyroscan.json")
    own = Pyro(gk_file=base)
    stored = loaded.parameter_dict["beta"].to(getattr(own.norms, own.gk_input.norm_convention))
    assert stored.m[0] == pytest.approx(0.15, rel=1e-12)


def test_other_codes_units_stay_pyros_standard_convention(tmp_path):
    base = gs2_template(tmp_path, bespoke=True)
    scan = {"scan": [{"parameter": "beta", "attr": "numerics", "location": ["beta"], "values": [0.15]},
                     {"units": "tglf"}]}
    (d,) = create_scan(str(base), scan, output_dir_base=str(tmp_path / "s"))
    p = Pyro(gk_file=base)
    expected = (0.15 * p.numerics.beta.to(p.norms.tglf).units).to(p.norms.gs2_bespoke).m
    assert expected != pytest.approx(0.15, rel=1e-3)
    assert f90nml.read(Path(d) / "input.in")["knobs"]["beta"] == pytest.approx(expected, rel=1e-12)


@pytest.mark.xfail(strict=True, reason="pyro GS2 writer multiplies aky by rmaj/r_geo; the reader does not undo it")
def test_pyro_gs2_aky_round_trips_when_r_geo_differs(tmp_path):
    base = gs2_template(tmp_path, bespoke=True)
    Pyro(gk_file=base).write_gk_file(tmp_path / "out.in")
    aky = [f90nml.read(f)["kt_grids_single_parameters"]["aky"] for f in (base, tmp_path / "out.in")]
    assert aky[1] == pytest.approx(aky[0], rel=1e-12)


def test_settings_are_outer_axes_with_a_joint_axis_and_survive_reload(tmp_path):
    from pyrokinetics.pyrohypercube import PyroHypercube

    cube = {"cube": [
        {"n_samples": 2},
        {"parameter": "electron_temp_gradient", "values": [0.0, 6.0]},
        {"cross": [{"parameter": "ky", "values": [0.1, 0.5]}]},
        {"flags": [{"seed": 3}]},
        {"gk_code": "GFTM"},
        {"code_flags": {"FIND_WIDTH": False}},
        {"settings": [
            {"parameter": "FILTER", "values": [0.5, 0.0]},
            {"joint": "nbasis", "parameters": [
                {"parameter": "NBASIS_MAX", "values": [8, 48]},
                {"parameter": "NXGRID", "attr": "numerics", "location": ["ntheta"], "values": [32, 56]},
            ]},
            {"parameter": "WIDTH", "values": [0.5, 1.25]},
        ]},
    ]}
    out = tmp_path / "x"
    dirs = create_scan(str(template_dir / "input.gs2"), cube, output_dir_base=str(out))
    assert len(dirs) == 2 * 2 * 2 * 2 * 2
    assert str(Path(dirs[0]).relative_to(out)) == "FILTER_0.5/nbasis_0000/WIDTH_0.5/sample_0000/ky_0.1"

    loaded = PyroHypercube(pyroscan_json=out / "pyroscan.json", load_base_pyro=True)
    assert [axis for axis, _ in loaded.axes()] == ["FILTER", "nbasis", "WIDTH", "sample", "ky"]
    filters, widths, kys = [0.5, 0.0], [0.5, 1.25], [0.1, 0.5]
    for d in dirs:
        f, nb, w, s, k = Path(d).relative_to(out).parts
        nbasis, nxgrid = {"nbasis_0000": (8, 32), "nbasis_0001": (48, 56)}[nb]
        deck = deck_text(d)
        for key, want in (("FILTER", float(f[7:])), ("WIDTH", float(w[6:])), ("NBASIS_MAX", nbasis), ("NXGRID", nxgrid)):
            assert float(re.search(rf"^{key}\s*=\s*(\S+)", deck, re.M | re.I)[1]) == want
        got = loaded.sample_pyro(
            int(s[7:]), FILTER=filters.index(float(f[7:])), nbasis=int(nb[7:]),
            WIDTH=widths.index(float(w[6:])), ky=kys.index(float(k[3:])),
        )
        assert float(got.gk_input.data["width"]) == float(w[6:])
        assert int(got.gk_input.data["nbasis_max"]) == nbasis and int(got.numerics.ntheta) == nxgrid

def test_runs_per_task_covers_every_run_once(tmp_path):
    import subprocess
    scan = {"scan": [{"parameter": "ky", "values": [0.1, 0.2, 0.3, 0.4, 0.5]}]}
    log = tmp_path / "ran.txt"
    slurm = {**SLURM, "runs_per_task": 2, "run_command": f"pwd >> {log}"}
    jobs = execute_scan(BASE, scan, slurm, output_dir_base=str(tmp_path / "s"), dry_run=True)
    array = tmp_path / "s" / "slurm_array.sh"
    assert "--array=0-2%" in array.read_text()
    for task in range(3):
        subprocess.run(["bash", str(array)], env={**os.environ, "SLURM_ARRAY_TASK_ID": str(task)}, check=True)
    assert log.read_text().splitlines() == [os.path.abspath(d) for d in jobs["run_dirs"]]


def test_runs_per_task_by_axis_never_spans_two_points(tmp_path):
    from gyrorun.builder import task_ranges
    out = tmp_path / "s"
    runs = [str(out / f"nbasis_{nb:04d}" / f"sample_{s:04d}") for nb in range(2) for s in range(5)]
    assert task_ranges(runs, str(out), 2) == [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)]
    assert task_ranges(runs, str(out), {"axis": "nbasis", "values": [5, 2]}) == [(1, 5), (6, 7), (8, 9), (10, 10)]
    with pytest.raises(ValueError, match="one value per point"):
        task_ranges(runs, str(out), {"axis": "nbasis", "values": [5]})


SHAT = {"parameter": "shat", "attr": "local_geometry", "location": ["shat"]}


def test_ideal_ballooning_redraws_unstable_cube_samples(tmp_path, monkeypatch):
    monkeypatch.setattr("gyrorun.builder.ideal_gamma", lambda pyro, check: pyro.local_geometry.shat.m - 2.0)
    cube = {"cube": [{"n_samples": 8}, {**SHAT, "values": [0.5, 3.0]}, {"flags": [{"seed": 0}]}, {"ideal_ballooning": {}}]}
    dirs = create_scan(BASE, cube, output_dir_base=str(tmp_path / "a"))
    create_scan(BASE, cube, output_dir_base=str(tmp_path / "b"))

    assert len(dirs) == 8
    shats = [Pyro(gk_file=Path(d) / "input.cgyro").local_geometry.shat.m for d in dirs]
    assert all(s <= 2.0 for s in shats)
    record = json.loads((tmp_path / "a" / "ideal_ballooning.json").read_text())
    assert record["rejected"] and all(r["shat"] > 2.0 for r in record["rejected"])
    assert record == json.loads((tmp_path / "b" / "ideal_ballooning.json").read_text())


def test_ideal_ballooning_warns_on_a_scan_and_runs_everything(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("gyrorun.builder.ideal_gamma", lambda pyro, check: pyro.local_geometry.shat.m - 2.0)
    scan = {"scan": [{**SHAT, "values": [1.0, 3.0]}, {"ideal_ballooning": {"threshold": 0.5}}]}
    dirs = create_scan(BASE, scan, output_dir_base=str(tmp_path / "s"))

    assert len(dirs) == 2
    assert "1/2 runs are ideal-ballooning unstable (> 0.5)" in capsys.readouterr().out
    assert json.loads((tmp_path / "s" / "ideal_ballooning.json").read_text())["gamma"] == {"shat_1.00": -1.0, "shat_3.00": 1.0}


def test_ideal_ballooning_solves_a_beta_prime_scan_on_a_b_unit_geometry(tmp_path):
    # pyro stores a scan's beta_prime in bref_B0, which its solver cannot mix with CGYRO's B_unit geometry
    from gyrorun.builder import IDEAL_BALLOONING, ideal_gamma
    base = Pyro(gk_file=BASE)
    bp = base.local_geometry.beta_prime.m
    scan = {"scan": [
        {"parameter": "beta_prime", "attr": "local_geometry", "location": ["beta_prime"], "values": [bp, 2.5 * bp]},
        {"gk_code": "GFTM"},
        {"ideal_ballooning": {}},
    ]}
    create_scan(BASE, scan, output_dir_base=str(tmp_path / "s"))
    gamma = list(json.loads((tmp_path / "s" / "ideal_ballooning.json").read_text())["gamma"].values())

    assert np.isfinite(gamma).all()
    assert np.isclose(gamma[0], ideal_gamma(base, IDEAL_BALLOONING), rtol=1e-6)
