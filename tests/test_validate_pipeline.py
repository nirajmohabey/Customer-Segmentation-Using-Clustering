"""Break a finished run in one way at a time. The validator must notice each one."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run
from pipeline.preprocess import PreprocessConfig, preprocess
from scripts import validate_pipeline

ASSIGNMENTS = "outputs/customer_segment_assignments.csv"


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    shutil.copytree(ROOT / "configs", root / "configs")
    config = root / "configs/config.yaml"
    text = config.read_text().replace("n_init: 25", "n_init: 10").replace("n_clusters: null", "n_clusters: 3")
    config.write_text(text.replace("stability_runs: 15", "stability_runs: 2"))
    (root / "data/raw").mkdir(parents=True)
    shutil.copy(ROOT / "data/raw/Customer_Data.csv", root / "data/raw")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run, "ROOT", root)
        assert run.main() == 0
    return root


@pytest.fixture
def project(finished, tmp_path):
    return Path(shutil.copytree(finished, tmp_path / "project"))


def edit(path, change):
    change(pd.read_csv(path, dtype={"CUST_ID": str})).to_csv(path, index=False)


def test_complete_run_passes(project, capsys):
    assert validate_pipeline.main(project) == 0
    # The bundled file has 8,950 customers. One has no credit limit and is not modeled.
    assert "8949 customers" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda d: d.drop(index=5), "1 modeled customers are missing"),
        (lambda d: pd.concat([d, d.iloc[[5]]]), "share an ID"),
        # The row count is still right here.
        (lambda d: pd.concat([d.drop(index=5), d.iloc[[6]]]), "1 modeled customers are missing"),
        (lambda d: d.assign(CUST_ID=d.CUST_ID.where(d.index != 5)), "have no ID"),
        (lambda d: d.assign(CUST_ID=d.CUST_ID.where(d.index != 5, "C99999")), "were not modeled"),
        (lambda d: d.assign(cluster_id=d.cluster_id.where(d.index != 5, (d.cluster_id + 1) % 3)), "Cluster totals differ"),
    ],
    ids=["dropped", "repeated", "swapped", "blank", "unknown", "moved"],
)
def test_damaged_assignments_fail(project, capsys, change, message):
    edit(project / ASSIGNMENTS, change)
    assert validate_pipeline.main(project) == 1
    assert message in capsys.readouterr().out


def test_wrong_summary_and_report_totals_fail(project, capsys):
    edit(project / "outputs/cluster_summary.csv", lambda d: d.assign(n_customers=d.n_customers + 1))
    path = project / "outputs/evaluation_report.json"
    report = json.loads(path.read_text())
    report["cluster_size_distribution"]["total_customers"] = 8950
    path.write_text(json.dumps(report))
    assert validate_pipeline.main(project) == 1
    out = capsys.readouterr().out
    assert "vs summary" in out and "Report covers 8950" in out


def test_missing_output_fails(project, capsys):
    (project / "outputs/cluster_summary.csv").unlink()
    assert validate_pipeline.main(project) == 1
    assert "cluster_summary.csv" in capsys.readouterr().out


@pytest.mark.parametrize("ids", [["a", "a", "b"], ["a", None, "b"], ["a", " ", "b"], ["a", "a ", "b"]])
def test_source_ids_must_be_unique_and_present(ids):
    frame = pd.DataFrame({"CUST_ID": ids, "BALANCE": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        preprocess(frame, PreprocessConfig("CUST_ID", []))
