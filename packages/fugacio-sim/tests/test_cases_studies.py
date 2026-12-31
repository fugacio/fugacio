from __future__ import annotations

import csv
import io
import json
import os
import stat

import pytest

from fugacio.sim.cases import (
    CaseRunner,
    CaseWorkspace,
    ProcessCase,
    SolverOptions,
    optimize,
    sensitivities,
    sweep,
)
from fugacio.sim.cases.cli import main
from fugacio.sim.cases.examples import example_case
from fugacio.sim.cases.jsonio import write_json
from fugacio.sim.cases.reports import artifact_csv


def quantity_of(value, unit):
    return {"value": value, "unit": unit}


@pytest.fixture(scope="module")
def runner():
    return CaseRunner(example_case())


def test_sweep_preserves_failed_points_and_can_be_reopened(tmp_path, runner):
    workspace = CaseWorkspace(tmp_path)
    study = sweep(
        runner,
        {"temperature": [{"value": t, "unit": "K"} for t in (340, 360, 450)]},
        workspace=workspace,
    )
    assert not study.accepted
    assert study.artifact["accepted_count"] == 2
    assert study.artifact["failed_count"] == 1
    assert len(study.runs) == 2
    assert study.artifact["points"][2]["error_type"] == "CaseValidationError"
    assert workspace.load_artifact(study.study_id) == study.artifact
    assert all(workspace.load_run(r.run_id).accepted for r in study.runs)
    with pytest.raises(ValueError, match="max_points"):
        sweep(runner, {"temperature": [{"value": 350, "unit": "K"}] * 101})


def test_interrupted_sweep_retains_completed_runs(tmp_path, runner, monkeypatch):
    workspace = CaseWorkspace(tmp_path)
    original = runner.run
    completed = []

    def interrupted(overrides=None, **kwargs):
        if completed:
            raise KeyboardInterrupt
        run = original(overrides, **kwargs)
        completed.append(run)
        return run

    monkeypatch.setattr(runner, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sweep(
            runner,
            {"temperature": [{"value": 350, "unit": "K"}, {"value": 360, "unit": "K"}]},
            workspace=workspace,
        )
    assert workspace.load_run(completed[0].run_id) == completed[0]
    assert len(list((tmp_path / "artifacts").glob("*.json"))) == 1


@pytest.mark.parametrize("kind", ["sensitivities", "optimization"])
def test_failed_baseline_is_saved_without_a_study_claim(tmp_path, kind):
    from fugacio.sim.cases import ProcessCase

    d = example_case().to_dict()
    d["specifications"] = [
        {
            "name": "impossible",
            "parameter": "temperature",
            "metric": "product_temperature",
            "target": {"value": 500, "unit": "K"},
            "tolerance": {"value": 0.001, "unit": "delta_K"},
        }
    ]
    d["parameters"]["flow"] = {"value": 1, "unit": "mol/s", "lower": 0.5, "upper": 2}
    d["feeds"]["feed"]["flow"] = {"parameter": "flow"}
    runner = CaseRunner(ProcessCase.from_dict(d), options=SolverOptions(specification_iterations=0))
    workspace = CaseWorkspace(tmp_path)
    study = (
        sensitivities(runner, ["flow"], ["duty"], derivative_mode="reverse", workspace=workspace)
        if kind == "sensitivities"
        else optimize(
            runner, ["flow"], "annual_cost", derivative_mode="reverse", workspace=workspace
        )
    )
    assert not study.accepted
    assert not workspace.load_run(study.artifact["baseline_id"]).accepted
    assert workspace.load_artifact(study.study_id)["reason"].startswith("The baseline failed")
    assert study.artifact["request"]["derivative_mode"] == "reverse"
    assert study.artifact["request"]["derivative_batch_size"] == 1


def test_sensitivity_verifies_units_and_rejects_boundary_claim(runner):
    study = sensitivities(runner, ["temperature"], ["duty"])
    assert study.accepted
    metric = study.artifact["results"][0]["metrics"]["duty"]
    assert metric["relative_error"] < 1e-5
    assert metric["autodiff_display"] == pytest.approx(metric["autodiff_si"] / 1000)
    boundary = sensitivities(
        runner, ["temperature"], ["duty"], overrides={"temperature": {"value": 310, "unit": "K"}}
    )
    assert not boundary.accepted
    assert "interval" in boundary.artifact["results"][0]["reason"]


def test_eo_study_preserves_implicit_derivatives():
    runner = CaseRunner(example_case(), options=SolverOptions(backend="eo"))
    study = sensitivities(runner, ["temperature"], ["duty"])
    assert study.accepted
    assert study.artifact["results"][0]["metrics"]["duty"]["relative_error"] < 1e-5


@pytest.mark.parametrize("release_caches", [False, True])
def test_optimization_meets_constraint_and_retains_baseline(runner, release_caches):
    study = optimize(
        runner,
        ["temperature"],
        "annual_cost",
        release_caches=release_caches,
        constraints=[
            {
                "metric": "product_temperature",
                "lower": {"value": 360, "unit": "K"},
                "tolerance": {"value": 1e-5, "unit": "delta_K"},
            }
        ],
    )
    assert study.accepted
    assert len(study.runs) == 2
    assert study.runs[1].to_dict()["parameters"]["temperature"]["value_si"] == pytest.approx(
        360, abs=1e-5
    )
    assert study.artifact["feasibility"][0]["accepted"]
    assert study.artifact["comparison"]["baseline_id"] == study.runs[0].run_id
    assert all(c["accepted"] for c in study.artifact["initialization_checks"])


def test_infeasible_optimization_does_not_promote_finite_candidate(runner):
    study = optimize(
        runner,
        ["temperature"],
        "annual_cost",
        max_iterations=3,
        constraints=[
            {
                "metric": "product_temperature",
                "lower": {"value": 500, "unit": "K"},
                "tolerance": {"value": 1e-5, "unit": "delta_K"},
            }
        ],
    )
    assert not study.accepted
    assert not study.artifact["feasibility"][0]["accepted"]


def test_two_variable_design_meets_temperature_and_throughput_constraints():
    d = example_case().to_dict()
    d["parameters"]["flow"] = {"value": 1.5, "unit": "mol/s", "lower": 0.5, "upper": 2}
    d["feeds"]["feed"]["flow"] = {"parameter": "flow"}
    d["metrics"]["throughput"] = {
        "expression": {"stream": "product", "property": "flow"},
        "unit": "mol/s",
    }
    runner = CaseRunner(ProcessCase.from_dict(d))
    gradient = sensitivities(
        runner, ["flow", "temperature"], ["duty", "throughput"], release_caches=True
    )
    assert gradient.accepted, gradient.artifact
    study = optimize(
        runner,
        ["flow", "temperature"],
        "annual_cost",
        release_caches=True,
        constraints=[
            {
                "metric": "product_temperature",
                "lower": {"value": 360, "unit": "K"},
                "tolerance": {"value": 1e-5, "unit": "delta_K"},
            },
            {
                "metric": "throughput",
                "lower": {"value": 1.2, "unit": "mol/s"},
                "tolerance": {"value": 1e-7, "unit": "mol/s"},
            },
        ],
    )
    assert study.accepted, study.artifact
    assert study.artifact["release_caches"] and gradient.artifact["release_caches"]
    final = study.runs[-1].to_dict()["parameters"]
    assert final["flow"]["value_si"] == pytest.approx(1.2, abs=1e-7)
    assert final["temperature"]["value_si"] == pytest.approx(360, abs=1e-5)


def test_annual_rate_objective_is_scaled_to_reach_its_bound(runner):
    study = optimize(runner, ["temperature"], "annual_cost")
    assert study.accepted
    assert study.runs[1].to_dict()["parameters"]["temperature"]["value_si"] == pytest.approx(
        310, abs=1e-5
    )


def test_optimizer_rejects_a_seed_dependent_final_metric(runner, monkeypatch):
    original = runner.evaluate

    def changed_branch(parameters=None, **kwargs):
        e = original(parameters, **kwargs)
        if kwargs.get("initialization") is not None:
            e = e._replace(metrics={**e.metrics, "annual_cost": 2 * e.metrics["annual_cost"]})
        return e

    monkeypatch.setattr(runner, "evaluate", changed_branch)
    study = optimize(runner, ["temperature"], "annual_cost")
    assert study.artifact["optimizer"]["success"]
    assert study.runs[1].accepted
    assert not study.artifact["initialization_checks"][0]["accepted"]
    assert not study.accepted


def test_cli_complete_saved_workflow(tmp_path, capsys):
    case, output, report = tmp_path / "case.json", tmp_path / "run.json", tmp_path / "report.md"
    workspace = tmp_path / "workspace"
    assert main(["example", "heater", str(case)]) == 0
    assert main(["validate", str(case)]) == 0
    assert (
        main(
            [
                "run",
                str(case),
                "--workspace",
                str(workspace),
                "--output",
                str(output),
                "--report",
                str(report),
            ]
        )
        == 0
    )
    from fugacio.sim.cases import CaseRun

    run = CaseRun.load(output)
    assert main(["inspect", run.run_id, "--workspace", str(workspace)]) == 0
    assert report.read_text() == run.markdown()
    assert run.markdown() in capsys.readouterr().out
    assert main(["inspect", run.run_id, "--workspace", str(workspace), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == run.to_dict()
    request = tmp_path / "sweep.json"
    write_json(request, {"grid": {"temperature": [{"value": 600, "unit": "K"}]}})
    assert main(["sweep", str(case), str(request), "--workspace", str(workspace)]) == 2
    assert main(["inspect", "../bad", "--workspace", str(workspace)]) == 1
    assert "isn't an artifact ID" in capsys.readouterr().err


def test_cli_reports_every_artifact_kind_with_readable_files(tmp_path, capsys):
    case, output = tmp_path / "case.json", tmp_path / "run.json"
    workspace = tmp_path / "workspace"
    assert main(["example", "heater", str(case)]) == 0
    previous = os.umask(0o022)
    try:
        assert main(["run", str(case), "--workspace", str(workspace), "--output", str(output)]) == 0
    finally:
        os.umask(previous)
    assert stat.S_IMODE(output.stat().st_mode) == 0o644
    from fugacio.sim.cases import CaseRun

    report = CaseRun.load(output).markdown()
    assert "| x methane | x ethane |" in report
    assert "kg/s" in report and "Vapor fraction" in report
    capsys.readouterr()
    request = tmp_path / "sweep.json"
    write_json(request, {"grid": {"temperature": [{"value": 340, "unit": "K"}]}})
    main(["sweep", str(case), str(request), "--workspace", str(workspace), "--json"])
    sweep = json.loads(capsys.readouterr().out)
    assert main(["inspect", sweep["artifact_id"], "--workspace", str(workspace)]) == 0
    assert capsys.readouterr().out.startswith("# Sweep\n")


def test_cli_changes_a_parameter_and_finds_runs_by_a_short_id(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["example", "heater"]) == 0
    capsys.readouterr()
    runs = []
    for assignment in ("temperature=340", "temperature = 66.85 degC", "temperature=3.6e2K"):
        assert main(["run", "heater.json", "--set", assignment, "--json", "--csv", "run.csv"]) == 0
        runs.append(json.loads(capsys.readouterr().out))
    reached = [run["metrics"]["product_temperature"]["value"] for run in runs]
    assert reached == pytest.approx([340.0, 340.0, 360.0])

    with open("run.csv", newline="") as file:
        streams = {row["stream"]: row for row in csv.DictReader(file)}
    assert float(streams["product"]["temperature, K"]) == pytest.approx(360.0)
    assert float(streams["product"]["methane, mol/s"]) == pytest.approx(0.8)

    short = [run["artifact_id"][:8] for run in runs]
    assert main(["compare", short[0], short[2]]) == 0
    assert "Comparison" in capsys.readouterr().out
    for argv, message in (
        (["run", "heater.json", "--set", "pressure=2"], "no parameter 'pressure'; it has temp"),
        (["run", "heater.json", "--set", "temperature"], "NAME=VALUE"),
        (["run", "heater.json", "--set", "temperature=340 bar"], "temperature"),
        (["inspect", "0000"], "no artifact 0000"),
        (["example", "recycle", "heater.json"], "has a different case"),
    ):
        assert main(argv) == 1
        assert message in capsys.readouterr().err


def test_sweep_table_for_a_spreadsheet(runner):
    grid = [{"value": t, "unit": "K"} for t in (340, 600)]  # The second is out of bounds.
    table = artifact_csv(sweep(runner, {"temperature": grid}).artifact)
    first, second = csv.DictReader(io.StringIO(table))
    assert first["accepted"] == "True" and second["accepted"] == "False"
    assert float(first["temperature, K"]) == 340 and float(first["duty, kW"]) > 0
    assert second["duty, kW"] == ""


def test_cli_refuses_a_table_named_like_a_workbook(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    example_case().save("heater.json")
    assert main(["run", "heater.json", "--csv", "run.xlsx"]) == 1
    assert "name it .csv" in capsys.readouterr().err
    assert not (tmp_path / "run.xlsx").exists()


def test_cli_describes_every_command_and_offers_overrides_only_to_run(capsys):
    for argv in (["--help"], ["--version"], ["sweep", "--help"], ["run", "--help"]):
        with pytest.raises(SystemExit) as stopped:
            main(argv)
        assert stopped.value.code == 0
    text = capsys.readouterr().out
    assert "solve a case, audit it, and save the run" in text
    assert text.count("--overrides OVERRIDES") == 2  # the usage and the option of `run`
    with pytest.raises(SystemExit) as stopped:
        main(["sweep", "case.json", "request.json", "--overrides", "values.json"])
    assert stopped.value.code == 1  # 2 means that a run failed its checks.


def test_optimization_reports_shadow_prices(runner):
    limit = {"metric": "product_temperature", "tolerance": {"value": 1e-4, "unit": "delta_K"}}
    at = {}
    for t in (355, 360, 365):
        study = optimize(
            runner,
            ["temperature"],
            "duty",
            constraints=[{**limit, "lower": {"value": t, "unit": "K"}}],
        )
        assert study.accepted
        at[t] = study
    best = {t: s.runs[1].to_dict()["metrics"]["duty"]["value"] for t, s in at.items()}
    price = at[360].artifact["feasibility"][0]
    # The duty that one more kelvin costs, from the multiplier and from new optima.
    assert price["shadow_price"] == pytest.approx((best[365] - best[355]) / 10, rel=1e-4)
    assert price["shadow_price_unit"] == "(kW)/(K increment)"
    assert at[360].artifact["active_bounds"] == []
    study = optimize(runner, ["temperature"], "duty", sense="max")
    (bound,) = study.artifact["active_bounds"]
    assert (bound["variable"], bound["bound"]) == ("temperature", "upper")
    assert bound["shadow_price_si"] > 0  # A higher limit would raise the largest duty.


def test_optimizer_names_an_infeasible_design_and_survives_failed_trials(runner, monkeypatch):
    tolerance = {"value": 1e-4, "unit": "delta_K"}
    limit = {"metric": "product_temperature", "tolerance": tolerance}
    study = optimize(
        runner,
        ["temperature"],
        "annual_cost",
        constraints=[{**limit, "lower": {"value": 500, "unit": "K"}}],
    )
    assert study.artifact["optimizer"]["status"] == "infeasible"
    original, refused = runner.validate_values, []

    def refuses_first_step(values):
        if not refused and float(values["temperature"]) != 350:
            refused.append(float(values["temperature"]))
            raise RuntimeError("intentional")
        original(values)

    monkeypatch.setattr(runner, "validate_values", refuses_first_step)
    study = optimize(runner, ["temperature"], "annual_cost")
    assert study.accepted, study.artifact["optimizer"]
    assert study.runs[1].to_dict()["parameters"]["temperature"]["value_si"] == pytest.approx(310)
    assert [p["reason"] for p in study.artifact["history"]].count("intentional") == 1


@pytest.mark.parametrize(
    "command,request_,message",
    [
        ("sweep", {"grids": {}}, 'request: unknown field "grids"; did you mean "grid"?'),
        ("sweep", [], "request: expected an object, not []"),
        ("sweep", {"grid": {"temp": []}}, 'grid[0]: unknown parameter "temp"'),
        (
            "sweep",
            {"grid": {"temperature": [{"value": 350, "unit": "degK"}]}},
            "grid.temperature[0].unit: expected a temperature in K, degC, degF, not",
        ),
        ("optimize", {"variables": ["temperature"]}, "request: missing objective; the fields are"),
        (
            "optimize",
            {"variables": ["temperature"], "objective": "cost"},
            'objective: unknown metric "cost"; did you mean "annual_cost"? Choose from',
        ),
        (
            "optimize",
            {"variables": ["temperature"], "objective": "duty", "sense": "minimize"},
            'sense: unknown sense "minimize"; did you mean "min"? Choose from min, max',
        ),
        (
            "optimize",
            {
                "variables": ["temperature"],
                "objective": "duty",
                "constraints": [{"metric": "duty", "tolerance": {"value": 1, "unit": "W"}}],
            },
            "constraints[0]: give lower, upper, or both; or give equal alone",
        ),
        (
            "sensitivities",
            {"parameters": ["temperature"], "metrics": ["duty", "duty"]},
            "metrics[1]: metric duty is listed twice",
        ),
        ("profile", {"warm_repeats": 0}, "warm_repeats: expected an integer in [1, 10], not 0"),
        ("profile", {"runner": None}, 'request: unknown field "runner"'),
    ],
)
def test_cli_names_the_mistake_in_a_study_request(tmp_path, capsys, command, request_, message):
    case, request = tmp_path / "case.json", tmp_path / "request.json"
    example_case().save(case)
    write_json(request, request_)
    assert main([command, str(case), str(request), "--workspace", str(tmp_path / "w")]) == 1
    assert capsys.readouterr().err.startswith("fugacio: error: " + message)


def test_cli_names_a_file_that_it_cannot_read(tmp_path, capsys):
    broken = tmp_path / "broken.json"
    broken.write_text('{"name": "x",}')
    assert main(["validate", str(broken)]) == 1
    error = capsys.readouterr().err
    assert (
        error.startswith(f"fugacio: error: {broken}: not valid JSON:") and "line 1 column" in error
    )
    assert main(["validate", str(tmp_path / "missing.json")]) == 1
    assert "missing.json" in capsys.readouterr().err
    broken.write_bytes(b"\xff\xfe{")
    assert main(["validate", str(broken), "--json"]) == 1
    assert "UTF-8" in json.loads(capsys.readouterr().err)["error"]


def test_cli_keeps_compiled_kernels_where_it_is_told(tmp_path, monkeypatch):
    from fugacio.sim import compilation
    from fugacio.sim.cases import cli

    used = []
    monkeypatch.setattr(cli, "enable_compilation_cache", used.append)
    monkeypatch.setattr(cli, "default_cache_directory", lambda: "default")
    monkeypatch.setattr(cli.jax, "config", _Config())
    for directory in (None, "chosen", "off"):
        cli._enable_cache(directory)
    assert used == ["default", "chosen"]
    monkeypatch.setattr(cli.jax.config, "jax_compilation_cache_dir", "already set")
    cli._enable_cache(None)
    assert used == ["default", "chosen"]
    monkeypatch.setattr(compilation.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    directory = compilation.default_cache_directory()
    assert directory.parent == tmp_path / "fugacio"
    assert directory == compilation.default_cache_directory()


class _Config:
    """Stands in for JAX's configuration, which the test must not change."""

    jax_compilation_cache_dir = None

    def update(self, name, value):
        assert (name, value) == ("jax_logging_level", "CRITICAL")


def test_sensitivity_to_a_price_takes_a_step_of_its_size():
    """In USD/J, a price is so small that a step of 1e-4 made it negative."""
    document = example_case().to_dict()
    document["parameters"]["price"] = {"value": 8, "unit": "USD/GJ"}
    document["economics"]["heating_price"] = {"parameter": "price"}
    study = sensitivities(CaseRunner(ProcessCase.from_dict(document)), ["price"], ["annual_cost"])
    assert study.accepted
    assert "None" not in study.markdown()


def test_an_optimum_at_a_bound_that_does_not_convert_exactly():
    """In SI units, 44 kmol/h came out above itself, so the bound was refused."""
    document = example_case().to_dict()
    flow = {"value": 20, "lower": 10, "upper": 44, "unit": "kmol/h"}
    document["parameters"]["throughput"] = flow
    document["feeds"]["feed"]["flow"] = {"parameter": "throughput"}
    runner = CaseRunner(ProcessCase.from_dict(document))
    study = optimize(runner, ["throughput"], "duty", sense="max")
    data = study.artifact
    assert study.accepted
    assert data["optimizer"]["iterations"] < 10
    assert study.runs[-1].to_dict()["parameters"]["throughput"]["value"] == pytest.approx(44.0)


def test_an_optimum_at_a_limit_of_a_unit_says_what_stopped_it():
    q = quantity_of
    case = {
        "schema_version": 1,
        "name": "letdown",
        "components": ["methane", "propane", "n-pentane"],
        "property_package": {"method": "pr"},
        "parameters": {"p": {"value": 15, "unit": "bar", "lower": 5, "upper": 40}},
        "feeds": {
            "f": {
                "flow": q(100, "mol/s"),
                "z": [0.5, 0.3, 0.2],
                "temperature": q(300, "K"),
                "pressure": q(20, "bar"),
            }
        },
        "units": [
            {
                "name": "drum",
                "kind": "flash",
                "inlets": ["f"],
                "outlets": ["g", "l"],
                "settings": {"t": q(300, "K"), "p": {"parameter": "p"}},
            },
            {
                "name": "k",
                "kind": "compressor",
                "inlets": ["g"],
                "outlets": ["o"],
                "settings": {"p_out": q(50, "bar")},
            },
        ],
        "metrics": {"work": {"expression": {"plant": "work"}, "unit": "kW"}},
    }
    study = optimize(CaseRunner(ProcessCase.from_dict(case)), ["p"], "work")
    # The drum can't exceed the 20 bar of its feed, whatever the bounds of the parameter say.
    best = study.runs[-1].to_dict()["parameters"]["p"]["value"]
    assert best == pytest.approx(20.0, rel=1e-5) and best <= 20.0
    assert study.accepted
    assert all(h["numerically_accepted"] for h in study.artifact["history"])
    (limit,) = [x for x in study.artifact["operating_limits"] if x["active"]]
    assert limit["unit"] == "drum" and 0 < limit["left_si"] < 1
    assert "at a limit of drum: a unit without shaft work can't raise pressure" in study.markdown()


def test_a_study_reports_its_progress():
    runner, told = CaseRunner(example_case("heater")), []
    grid = {"temperature": [quantity_of(350, "K"), quantity_of(360, "K")]}
    sweep(runner, grid, progress=told.append)
    assert told == ["Point 1 of 2 passed.", "Point 2 of 2 passed."]
    told.clear()
    study = optimize(runner, ["temperature"], "duty", max_iterations=2, progress=told.append)
    assert len(told) == len(study.artifact["history"])
    assert told[0].startswith("Design 1: duty is ") and told[0].endswith(" kW.")


def test_an_optimizer_that_runs_into_a_failure_says_what_stopped_it():
    q = quantity_of
    case = {
        "schema_version": 1,
        "name": "preheat",
        "components": ["n-hexane", "n-octane"],
        "property_package": {"method": "pr"},
        "parameters": {"t": {"value": 330, "unit": "K", "lower": 300, "upper": 400}},
        "feeds": {
            "f": {
                "flow": q(10, "mol/s"),
                "z": [0.5, 0.5],
                "temperature": q(300, "K"),
                "pressure": q(1, "bar"),
            }
        },
        "units": [
            {
                "name": "h",
                "kind": "heater",
                "inlets": ["f"],
                "outlets": ["hot"],
                "settings": {"t_out": {"parameter": "t"}},
            },
            {
                "name": "feed_pump",
                "kind": "pump",
                "inlets": ["hot"],
                "outlets": ["o"],
                "settings": {"p_out": q(5, "bar")},
            },
        ],
        "metrics": {"heat": {"expression": {"plant": "heat"}, "unit": "kW"}},
    }
    study = optimize(CaseRunner(ProcessCase.from_dict(case)), ["t"], "heat", sense="max")
    # The pump takes no vapor, so the most heat brings the feed to its bubble point.
    best = study.runs[-1].to_dict()["parameters"]["t"]["value"]
    assert 355 < best < 366
    assert not study.accepted
    assert "feed_pump: the liquid-pump model requires a liquid inlet" in study.markdown()
