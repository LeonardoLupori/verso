"""Tests for the elastix child process (``verso.engine._elastix_worker``).

The worker's own code runs here in-process: reading a job directory, calling
``register_section`` per section, writing ``result.json`` and speaking the
line protocol on stdout. ``register_section`` is replaced by a stub (the
native optimizer cannot run under pytest; what that function computes is
covered in ``test_elastix.py``). The stub binds each call to the real
signature, so a call the real function would reject fails here too.
"""

from __future__ import annotations

import inspect
import io
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from fakes import CORONAL_25UM
from verso.engine import _elastix_worker as worker
from verso.engine import elastix
from verso.engine.elastix import AutoCPResult, RegistrationInfo
from verso.engine.model.alignment import ControlPoint
from verso.engine.model.elastix import ElastixParams

_POINT = {"src_x": 1.0, "src_y": 2.0, "dst_x": 3.0, "dst_y": 4.0, "auto": True}
_PARAMS = ElastixParams(grid_spacing_um=900.0)


def _registered() -> AutoCPResult:
    """What the stub registration returns for every section."""
    return AutoCPResult([ControlPoint.from_dict(_POINT)], RegistrationInfo(similarity="atlas"))


# The same, as the worker writes it to ``result.json``.
_STORED = _registered().to_dict()
# A section with this anchoring makes the stub registration fail.
_FAILING = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


@pytest.fixture
def registrations(monkeypatch) -> list[dict]:
    """Stub ``register_section``; returns the arguments of each call, by name."""
    signature = inspect.signature(elastix.register_section)
    calls: list[dict] = []

    def stub(*args, **kwargs):
        arguments = dict(signature.bind(*args, **kwargs).arguments)
        calls.append(arguments)
        if list(arguments["anchoring"]) == _FAILING:
            raise ValueError("boom")
        return _registered()

    monkeypatch.setattr(elastix, "register_section", stub)
    return calls


def _write_job(job_dir: Path, sections: list[dict]) -> Path:
    """Write a job directory as ``ElastixWorker.generate`` does.

    Each section dict has ``id`` and may have ``anchoring``, ``mask`` and
    ``manual_cps``; section ``i`` gets an image filled with ``i + 1``, a
    template filled with ``10 * (i + 1)`` and labels filled with ``100 * (i + 1)``.
    """
    job_dir.mkdir()
    meta = []
    for i, section in enumerate(sections):
        np.save(job_dir / f"section_{i}.npy", np.full((2, 3), i + 1))
        np.save(job_dir / f"template_{i}.npy", np.full((2, 3), 10 * (i + 1)))
        np.save(job_dir / f"labels_{i}.npy", np.full((2, 3), 100 * (i + 1)))
        if "mask" in section:
            np.save(job_dir / f"mask_{i}.npy", section["mask"])
        meta.append(
            {
                "id": section["id"],
                "index": i,
                "anchoring": section.get("anchoring", CORONAL_25UM),
                "manual_cps": section.get("manual_cps", []),
                "has_mask": "mask" in section,
            }
        )
    job = {
        "atlas_shape": [8, 6, 10],
        "atlas_resolution_um": 10.0,
        "params": _PARAMS.to_dict(),
        "channel_names": ["DAPI", "GFP"],
        "sections": meta,
    }
    (job_dir / "job.json").write_text(json.dumps(job))
    return job_dir


def _result(job_dir: Path) -> dict:
    return json.loads((job_dir / "result.json").read_text())


def _progress(stdout: str) -> list[dict]:
    """The payloads of the progress lines; any other line fails the test."""
    prefix = elastix._WORKER_PROGRESS
    lines = stdout.splitlines()
    assert all(line.startswith(prefix) for line in lines), lines
    return [json.loads(line[len(prefix) :]) for line in lines]


def test_process_job_registers_each_section_with_its_own_inputs(tmp_path, registrations, capsys):
    mask = np.array([[True, False, False], [False, False, True]])
    manual = {"src_x": 5.0, "src_y": 6.0, "dst_x": 7.0, "dst_y": 8.0}
    job_dir = _write_job(
        tmp_path / "job", [{"id": "a"}, {"id": "b", "mask": mask, "manual_cps": [manual]}]
    )

    worker._process_job(job_dir)

    first, second = registrations
    assert first["section_img"].tolist() == [[1, 1, 1], [1, 1, 1]]
    assert first["template_img"].tolist() == [[10, 10, 10], [10, 10, 10]]
    assert first["labels_img"].tolist() == [[100, 100, 100], [100, 100, 100]]
    assert first["mask"] is None
    assert first["manual_cps"] == []
    assert second["section_img"].tolist() == [[2, 2, 2], [2, 2, 2]]
    assert second["template_img"].tolist() == [[20, 20, 20], [20, 20, 20]]
    assert second["labels_img"].tolist() == [[200, 200, 200], [200, 200, 200]]
    assert second["mask"].tolist() == mask.tolist()
    assert second["manual_cps"] == [ControlPoint(5.0, 6.0, 7.0, 8.0)]
    for call in registrations:
        assert call["anchoring"] == CORONAL_25UM
        assert call["atlas_shape"] == (8, 6, 10)
        assert call["atlas_resolution_um"] == 10.0
        assert call["params"] == _PARAMS
        assert call["channel_names"] == ["DAPI", "GFP"]
    assert _result(job_dir) == {"results": {"a": _STORED, "b": _STORED}, "errors": []}
    assert _progress(capsys.readouterr().out) == [
        {"done": 0, "total": 2, "id": "a"},
        {"done": 1, "total": 2, "id": "b"},
    ]


def test_a_failing_section_is_reported_and_the_others_still_run(tmp_path, registrations):
    job_dir = _write_job(
        tmp_path / "job", [{"id": "a"}, {"id": "bad", "anchoring": _FAILING}, {"id": "c"}]
    )

    worker._process_job(job_dir)

    assert _result(job_dir) == {"results": {"a": _STORED, "c": _STORED}, "errors": ["bad: boom"]}


def test_results_are_on_disk_before_the_next_section_starts(tmp_path, monkeypatch):
    """A native crash on a later section must not lose the earlier ones."""
    job_dir = _write_job(tmp_path / "job", [{"id": "a"}, {"id": "b"}])
    on_disk: list[dict] = []

    def stub(*args, **kwargs):
        on_disk.append(_result(job_dir))
        return _registered()

    monkeypatch.setattr(elastix, "register_section", stub)

    worker._process_job(job_dir)

    assert on_disk == [
        {"results": {}, "errors": []},
        {"results": {"a": _STORED}, "errors": []},
    ]


def test_serve_answers_every_job_and_stops_at_quit(tmp_path, registrations, monkeypatch, capsys):
    good = _write_job(tmp_path / "good", [{"id": "a"}])
    broken = tmp_path / "broken"  # a job directory without a job.json
    broken.mkdir()
    after_quit = _write_job(tmp_path / "after_quit", [{"id": "z"}])
    commands = [str(good), str(broken), elastix._WORKER_QUIT, str(after_quit)]
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(commands) + "\n"))

    worker.serve()

    # stdout is the protocol channel: these lines and nothing else.
    assert capsys.readouterr().out.splitlines() == [
        elastix._WORKER_READY,
        elastix._WORKER_PROGRESS + json.dumps({"done": 0, "total": 1, "id": "a"}),
        elastix._WORKER_DONE,
        elastix._WORKER_DONE,
    ]
    assert _result(good) == {"results": {"a": _STORED}, "errors": []}
    # The parent always finds a result file, even for a job that could not start.
    failed = _result(broken)
    assert failed["results"] == {}
    assert len(failed["errors"]) == 1 and failed["errors"][0].startswith("job failed: ")
    assert not (after_quit / "result.json").exists()
    assert len(registrations) == 2  # the warm-up registration and section "a"


def test_serve_is_ready_even_when_the_warm_up_registration_fails(monkeypatch, capsys):
    def failing(*args, **kwargs):
        raise RuntimeError("no optimizer")

    monkeypatch.setattr(elastix, "register_section", failing)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    worker.serve()

    assert capsys.readouterr().out.splitlines() == [elastix._WORKER_READY]


def test_main_refuses_to_run_without_serve(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["_elastix_worker"])

    with pytest.raises(SystemExit, match="--serve"):
        worker.main()


def test_the_worker_logs_under_verso_when_run_with_dash_m(monkeypatch):
    # ``python -m`` runs the module as __main__, where getLogger(__name__) would
    # be outside "verso" and its records never reach verso-elastix.log at INFO.
    monkeypatch.delitem(sys.modules, "verso.engine._elastix_worker", raising=False)
    # Any run name but "__main__", which would also run main().
    module = runpy.run_module("verso.engine._elastix_worker", run_name="__mp_main__")

    assert module["_log"].name.startswith("verso.")
