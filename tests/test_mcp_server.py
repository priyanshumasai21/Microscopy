"""Tests for the safety layer, lab notebook, literature service and the MCP server."""

from __future__ import annotations

import asyncio
import json
import math
import socket
import threading
import time
from typing import Any

import pytest

from agentic_afm.afm_mcp_server import AFMController, build_server, suggest_remedy
from agentic_afm.artifact_detector import train_detector
from agentic_afm.lab_notebook import LabNotebook
from agentic_afm.literature import (
    KNOWLEDGE_BASE,
    LiteratureService,
    ValencyClient,
    ValencyConfig,
    offline_entry,
)
from agentic_afm.safety import TipProtectionLayer, TipSafetyLimits
from agentic_afm.simulator_env import AFMSimulatorEnv, FaultType, ScanParams

N = 64


@pytest.fixture
def detector(shared_detector):
    shared_detector.reset()
    return shared_detector


@pytest.fixture
def controller(detector, tmp_path):
    detector.reset()
    env = AFMSimulatorEnv(n_pixels=N, seed=3)
    return AFMController(env=env, detector=detector, out_dir=tmp_path / "run",
                         literature=LiteratureService(None))


@pytest.fixture
def safety():
    return TipProtectionLayer(TipSafetyLimits(), scan_size_nm=1280.0)


# --------------------------------------------------------------------------- safety
class TestSafetyLayer:
    def test_in_envelope_is_approved_unchanged(self, safety):
        d = safety.check_scan_params(ScanParams(), {"scan_rate_hz": 1.5, "setpoint_ratio": 0.6})
        assert d.approved and not d.violations
        assert d.applied == {"scan_rate_hz": 1.5, "setpoint_ratio": 0.6}
        assert d.summary.startswith("APPROVED")

    @pytest.mark.parametrize("req,param", [
        ({"setpoint_ratio": 0.1}, "setpoint_ratio"),
        ({"setpoint_ratio": 0.99}, "setpoint_ratio"),
        ({"p_gain": 10}, "p_gain"),
        ({"scan_rate_hz": 50}, "scan_rate_hz"),
        ({"scan_rate_hz": float("nan")}, "scan_rate_hz"),
        ({"i_gain": -1}, "i_gain"),
        ({"z_piezo_voltage": 150}, "z_piezo_voltage"),
    ])
    def test_hard_violations_reject_whole_command(self, safety, req, param):
        d = safety.check_scan_params(ScanParams(), {**req, "drift_correction": True})
        assert not d.approved and d.applied == {}
        assert any(v.parameter == param and v.action == "rejected" for v in d.violations)
        assert d.summary.startswith("REJECTED") and len(d.summary) > 40   # carries an explanation

    def test_soft_setpoint_clamped_and_explained(self, safety):
        d = safety.check_scan_params(ScanParams(setpoint_ratio=0.5), {"setpoint_ratio": 0.3})
        assert d.approved and d.applied["setpoint_ratio"] == 0.35
        assert "repulsive" in d.clamped[0].reason

    def test_setpoint_step_limited(self, safety):
        d = safety.check_scan_params(ScanParams(setpoint_ratio=0.8), {"setpoint_ratio": 0.4})
        assert d.applied["setpoint_ratio"] == pytest.approx(0.6)

    def test_gain_step_limited(self, safety):
        d = safety.check_scan_params(ScanParams(), {"p_gain": 0.1})
        assert d.applied["p_gain"] == pytest.approx(0.4)

    def test_loop_gain_product_scaled(self, safety):
        cur = ScanParams(p_gain=2.0, i_gain=1.0)
        d = safety.check_scan_params(cur, {"i_gain": 2.0})           # P*I = 4 > 2.5
        assert d.approved
        assert d.applied["p_gain"] * d.applied["i_gain"] == pytest.approx(2.5, rel=1e-3)
        d2 = safety.check_scan_params(ScanParams(p_gain=2.4, i_gain=2.4), {"p_gain": 2.5})
        assert not d2.approved                                         # P*I = 6 > hard 5

    def test_rate_limit_tracks_bandwidth(self, safety):
        f_tuned = safety.max_scan_rate_hz(1.0)
        assert f_tuned == pytest.approx(10.0 / (2 * 1.28))
        assert safety.max_scan_rate_hz(0.25) == pytest.approx(f_tuned * 0.5)
        d = safety.check_scan_params(ScanParams(scan_rate_hz=3.5), {"p_gain": 0.5, "i_gain": 0.5})
        assert d.applied["scan_rate_hz"] == pytest.approx(safety.max_scan_rate_hz(0.25), rel=1e-3)
        assert any("bandwidth" in v.reason for v in d.violations)

    def test_force_estimate(self, safety):
        assert safety.mean_tapping_force_nn(1.0) == 0.0
        assert safety.mean_tapping_force_nn(0.0) == pytest.approx(40 * 20 / 400)

    def test_spectroscopy_guards(self, safety):
        ok = safety.check_spectroscopy(5, 5, "force_distance", (64, 64), 0, False, {5})
        assert ok.approved and "warning" in ok.info
        assert not safety.check_spectroscopy(5, 5, "force_distance", (64, 64), 0, True).approved
        assert not safety.check_spectroscopy(70, 5, "force_distance", (64, 64), 0, False).approved
        assert not safety.check_spectroscopy(5, 5, "raman", (64, 64), 0, False).approved
        assert not safety.check_spectroscopy(5, 5, "force_distance", (64, 64), 200, False).approved

    def test_rescan_window(self, safety):
        d = safety.check_rescan(70, -5, 64)
        assert d.approved and d.applied == {"start_row": 0, "end_row": 31}
        assert not safety.check_rescan(100, 120, 64).approved


# ------------------------------------------------------------------------- notebook
class TestLabNotebook:
    def test_files_entries_metrics(self, tmp_path):
        nb = LabNotebook(tmp_path / "nb", meta={"sample": "x"})
        nb.log("diagnosis", "Ringing found", {"rows": [1, 2]}, instrument_time_s=12.5, tool="t")
        nb.bump("safety.rejected")
        nb.bump("spectroscopy.by_mode.force_distance", 2)
        text = nb.log_path.read_text()
        assert "Ringing found" in text and "t=12.5 s" in text and "| sample | x |" in text
        m = json.loads(nb.metrics_path.read_text())
        assert m["safety"]["rejected"] == 1 and m["spectroscopy"]["by_mode"]["force_distance"] == 2
        assert m["instrument_time_s"] == 12.5

    def test_references_deduplicated_and_listed(self, tmp_path):
        nb = LabNotebook(tmp_path / "nb")
        assert nb.add_reference({"citation": "A paper", "doi": "10.1/x"})
        assert not nb.add_reference({"citation": "A paper again", "doi": "10.1/X"})
        nb.finalize()
        text = nb.log_path.read_text()
        assert "## References" in text and "https://doi.org/10.1/x" in text
        assert "finished_utc" in json.loads(nb.metrics_path.read_text())


# ------------------------------------------------------------------------ literature
class TestLiterature:
    @pytest.mark.parametrize("topic", [f.value for f in FaultType] + ["spectroscopy", "drift"])
    def test_offline_entries(self, topic):
        e = offline_entry(topic)
        assert e["physical_cause"] and e["remedies"] and e["valency_query"]
        assert all(r["citation"] for r in e["references"])

    def test_unknown_topic(self):
        with pytest.raises(KeyError):
            offline_entry("gremlins")

    def test_host_side_mode_without_valency(self):
        out = asyncio.run(LiteratureService(None).query("pid_ringing", "on soft polymer"))
        assert out["source"] == "offline" and out["valency_status"] == "host-side"
        assert out["valency_query"].endswith("on soft polymer")
        assert "record_literature_reference" in out["next_step"]

    def test_unreachable_valency_falls_back(self):
        svc = LiteratureService(ValencyClient(ValencyConfig(url="http://127.0.0.1:9/mcp", timeout_s=2)))
        out = asyncio.run(svc.query("parachuting"))
        assert out["source"] == "offline" and out["valency_status"].startswith("error: ")
        assert "ExceptionGroup" not in out["valency_status"]

    def test_from_env(self, monkeypatch):
        monkeypatch.delenv("VALENCY_MCP_URL", raising=False)
        assert LiteratureService.from_env().valency is None
        monkeypatch.setenv("VALENCY_MCP_URL", "https://example.invalid/mcp")
        monkeypatch.setenv("VALENCY_SEARCH_TOOL", "find")
        cfg = LiteratureService.from_env().valency.config
        assert cfg.url.endswith("/mcp") and cfg.search_tool == "find"


@pytest.fixture
def mock_valency():
    """A local MCP server standing in for Valency, recording the auth header it receives."""
    uvicorn = pytest.importorskip("uvicorn")
    from mcp.server.mcpserver import MCPServer
    from starlette.middleware.base import BaseHTTPMiddleware

    seen: dict[str, Any] = {}
    mock = MCPServer("valency-mock")

    @mock.tool()
    def list_collections() -> dict[str, Any]:
        return {"collections": []}

    @mock.tool()
    def search_papers(query: str) -> str:
        """Search papers."""
        seen["query"] = query
        return "Dynamic atomic force microscopy methods (2002) doi:10.1016/S0167-5729(02)00077-8"

    class Capture(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            seen["auth"] = request.headers.get("authorization")
            return await call_next(request)

    app = mock.streamable_http_app()
    app.add_middleware(Capture)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}/mcp", seen
    server.should_exit = True
    thread.join(timeout=5)


def test_server_side_valency_query(mock_valency):
    url, seen = mock_valency
    svc = LiteratureService(ValencyClient(ValencyConfig(url=url, api_key="k123")))
    out = asyncio.run(svc.query("parachuting"))
    assert out["source"] == "valency+offline" and out["valency_status"] == "ok"
    assert out["valency"]["tool"] == "search_papers"              # auto-detected
    assert "10.1016/S0167-5729(02)00077-8" in out["valency"]["results_text"]
    assert seen["auth"] == "Bearer k123" and "parachuting" in seen["query"]


# ------------------------------------------------------------------------ controller
def test_suggest_remedy_covers_all_faults():
    p = ScanParams()
    assert suggest_remedy("pid_ringing", p)["update"]["p_gain"] < p.p_gain
    up = suggest_remedy("parachuting", p)["update"]
    assert up["setpoint_ratio"] < p.setpoint_ratio and up["scan_rate_hz"] < p.scan_rate_hz
    assert suggest_remedy("thermal_drift", p)["update"] == {"drift_correction": True}
    assert suggest_remedy("tip_contamination", p)["update"] == {}
    assert suggest_remedy("none", p)["update"] == {}


class TestController:
    def test_closed_loop_fixes_ringing(self, controller):
        c = controller
        assert c.scan_next_lines(20)["frame_complete"] is False
        c.inject_fault("pid_ringing", magnitude=6.0)
        out = c.scan_next_lines(12)
        assert any(e["artifact_type"] == "pid_ringing" for e in out["new_artifact_events"])
        bad_rows = [r for r in out["pending_corrupted_rows"] if r >= 18]
        assert bad_rows

        lit = c.query_troubleshooting_literature("pid_ringing")
        assert lit["ok"] and lit["suggested_remedy"]["update"]

        for _ in range(4):                     # iterate the remedy through the safety layer
            diag = c.detect_scan_artifact(8)
            if diag["artifact_type"] != "pid_ringing":
                break
            res = c.update_scan_params(**diag["suggested_remedy"]["update"], reason="ringing")
            assert res["ok"]
            c.scan_next_lines(4)
        assert c.env.params.p_gain * c.env.params.i_gain < 0.35

        rescan = c.rescan_line_window(min(bad_rows), max(bad_rows), reason="post-fix")
        assert rescan["ok"]
        assert len(rescan["still_corrupted_rows"]) <= 0.25 * len(bad_rows)
        gt = rescan["simulation_ground_truth"]
        assert gt["rmse_after_nm"] < gt["rmse_before_nm"]

        m = json.loads(c.notebook.metrics_path.read_text())
        assert m["param_updates"] >= 2 and m["lines_rescanned"] == len(range(min(bad_rows), max(bad_rows) + 1))
        assert any(d["type"] == "pid_ringing" for d in m["diagnoses"]) and m["references"] >= 3
        log = c.notebook.log_path.read_text()
        for kind in ("Diagnosis", "Safety", "Param Update", "Rescan", "Literature", "Fault Injection"):
            assert kind in log

    def test_rejected_command_changes_nothing(self, controller):
        before = controller.env.params.__dict__.copy()
        res = controller.update_scan_params(setpoint_ratio=0.05, scan_rate_hz=0.5)
        assert not res["ok"] and res["changed"] == {}
        assert controller.env.params.__dict__ == before
        assert json.loads(controller.notebook.metrics_path.read_text())["safety"]["rejected"] >= 1

    def test_spectroscopy_blocked_while_tip_contaminated(self, controller):
        controller.scan_next_lines(16)
        controller.last_detection = {"artifact_type": "tip_contamination", "line_is_corrupted": True}
        res = controller.acquire_point_spectroscopy(10, 10)
        assert not res["ok"] and "contamination" in res["summary"]
        controller.last_detection = None
        ok = controller.acquire_point_spectroscopy(10, 10)
        assert ok["ok"] and set(ok["properties"]) == {"adhesion_nn", "modulus_gpa"}
        assert len(ok["curve"]["x"]) <= 80

    def test_targets_skip_corrupted_rows_and_learn(self, controller):
        assert not controller.propose_spectroscopy_targets(3)["ok"]   # nothing scanned yet
        controller.scan_next_lines(64)
        controller.pending_corrupted_rows.update(range(20, 30))
        out = controller.propose_spectroscopy_targets(4)
        assert out["ok"] and out["targets"]
        assert all(not 20 <= t["y"] < 30 for t in out["targets"])
        for t in out["targets"]:
            controller.acquire_point_spectroscopy(t["x"], t["y"])
        assert len(controller.learner.observations) == len(out["targets"])

    def test_status_lines_notebook_reset(self, controller):
        controller.scan_next_lines(5)
        st = controller.get_instrument_status()
        assert st["rows_scanned"] == 5 and st["safe_envelope"]["max_scan_rate_hz"] > 0
        lines = controller.get_latest_scan_lines(2, ["height", "bogus"], max_points=16)
        assert lines["channels"] == ["height"] and len(lines["lines"][0]["trace"]["height"]) == 16
        controller.record_literature_reference("A paper", "supports the fix", "Doe", "2024", doi="10.9/z")
        nb = controller.get_lab_notebook(5)
        assert nb["metrics"]["references"] == 1 and len(nb["entries"]) <= 5
        controller.reset_frame()
        assert controller.env.n_lines_acquired == 0 and not controller.pending_corrupted_rows
        assert controller.tool_calls[-1]["tool"] == "reset_frame"
        assert controller.finalize()["ok"]


# ----------------------------------------------------------------------- MCP protocol
def test_mcp_protocol_roundtrip(controller):
    from mcp.client.client import Client

    server = build_server(controller)

    async def run():
        async with Client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert {"get_latest_scan_lines", "detect_scan_artifact", "update_scan_params",
                    "rescan_line_window", "acquire_point_spectroscopy",
                    "query_troubleshooting_literature"} <= names
            r = await client.call_tool("scan_next_lines", {"n": 6})
            assert not r.is_error and r.structured_content["lines"][0]["row"] == 0
            r = await client.call_tool("update_scan_params", {"p_gain": 50})
            assert r.structured_content["ok"] is False
            assert "REJECTED" in r.structured_content["summary"]
            r = await client.call_tool("query_troubleshooting_literature", {"artifact_type": "drift"})
            assert r.structured_content["topic"] == "thermal_drift"
            r = await client.call_tool("acquire_point_spectroscopy", {"x": 3, "y": 3})
            assert r.structured_content["ok"]
            assert math.isfinite(r.structured_content["properties"]["modulus_gpa"])

    asyncio.run(run())
    tools_called = [c["tool"] for c in controller.tool_calls]
    assert tools_called[:2] == ["scan_next_lines", "update_scan_params"]


def test_knowledge_base_covers_every_fault():
    assert {f.value for f in FaultType} <= set(KNOWLEDGE_BASE)
