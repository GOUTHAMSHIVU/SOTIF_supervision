"""
test_supervisor_pipeline.py
---------------------------
Unit and integration tests for the SOTIF dual-branch supervisor pipeline.

Tests are grouped by layer:

  1. Supervisor.combine()         — pure logic, no model loading
  2. BranchAMonitor.score()       — model mocked with unittest.mock
  3. extract_series()             — JSONL parse round-trip
  4. Pipeline integration         — fake JSONL → extract_series → summary stats

Run with:
    pytest tests/test_supervisor_pipeline.py -v
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Helpers — fake data builders
# ---------------------------------------------------------------------------

def _make_branch_a_result(
    odd_status: str = "IN_ODD",
    content_anomaly_score: float = 1.5,
    tau_c: float = 3.0,
    weather_class: str = "CLEAR",
    weather_score: float = 0.8,
    tau_w: float = 2.0,
    weather_confidence: float = 0.92,
    env_status: str = "GOOD",
    valid: bool = True,
) -> dict:
    """Return a Branch A result dict matching BranchAMonitor.score() output."""
    return {
        "odd_status":             odd_status,
        "content_anomaly_score":  content_anomaly_score,
        "content_threshold":      tau_c,
        "content_anomaly_flag":   content_anomaly_score > tau_c,
        "weather_class":          weather_class,
        "weather_score":          weather_score,
        "weather_threshold":      tau_w,
        "weather_confidence":     weather_confidence,
        "environment_status":     env_status,
        "valid":                  valid,
    }


def _make_frame_record(
    frame_idx: int = 0,
    timestamp_ms: float = 0.0,
    detections: list | None = None,
) -> "FrameRecord":
    """Build a minimal FrameRecord without loading any model."""
    from src.monitor.runner import FrameRecord, PersonDetectionRecord

    dets = detections or []
    return FrameRecord(
        frame_idx             = frame_idx,
        timestamp_ms          = timestamp_ms,
        n_person_predictions  = len(dets),
        n_flagged             = sum(1 for d in dets if d.flagged),
        detections            = dets,
    )


def _make_detection(
    frame_idx: int = 0,
    ts_ms: float = 0.0,
    x1: float = 10, y1: float = 20, x2: float = 50, y2: float = 120,
    yolo_conf: float = 0.75,
    mahalanobis: float = 5.0,
    flagged: bool = False,
) -> "PersonDetectionRecord":
    from src.monitor.runner import PersonDetectionRecord
    return PersonDetectionRecord(
        frame_idx    = frame_idx,
        timestamp_ms = ts_ms,
        x1=x1, y1=y1, x2=x2, y2=y2,
        yolo_conf    = yolo_conf,
        mahalanobis  = mahalanobis,
        flagged      = flagged,
    )


# ---------------------------------------------------------------------------
# 1. Supervisor.combine() — interface contract
# ---------------------------------------------------------------------------

class TestSupervisorCombine:
    """Supervisor.combine() must produce the exact spec JSON schema."""

    def test_top_level_keys(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result()
        fr = _make_frame_record(frame_idx=7, timestamp_ms=700.0)
        rec = Supervisor.combine(ba, fr, branch_b_threshold=12.5)
        assert set(rec.keys()) == {"frame_id", "timestamp", "branch_a", "branch_b"}

    def test_frame_id_and_timestamp(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result()
        fr = _make_frame_record(frame_idx=42, timestamp_ms=1234.0)
        rec = Supervisor.combine(ba, fr, branch_b_threshold=10.0)
        assert rec["frame_id"] == 42
        assert abs(rec["timestamp"] - 1.234) < 1e-3

    def test_branch_a_fields_present(self):
        from src.suprevisor.supervisor import Supervisor
        expected_a_keys = {
            "odd_status", "content_anomaly_score", "content_threshold",
            "content_anomaly_flag", "weather_class", "weather_score",
            "weather_threshold", "weather_confidence", "environment_status", "valid",
        }
        ba = _make_branch_a_result()
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert expected_a_keys.issubset(set(rec["branch_a"].keys()))

    def test_branch_b_fields_present(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result()
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert set(rec["branch_b"].keys()) == {
            "persons_detected", "persons_flagged", "threshold", "objects"
        }

    def test_branch_b_threshold_stored_correctly(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result()
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, branch_b_threshold=15.75)
        assert abs(rec["branch_b"]["threshold"] - 15.75) < 1e-4

    def test_no_detections(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result()
        fr = _make_frame_record(detections=[])
        rec = Supervisor.combine(ba, fr, 10.0)
        assert rec["branch_b"]["persons_detected"] == 0
        assert rec["branch_b"]["persons_flagged"] == 0
        assert rec["branch_b"]["objects"] == []

    def test_single_detection_not_flagged(self):
        from src.suprevisor.supervisor import Supervisor
        det = _make_detection(yolo_conf=0.80, mahalanobis=4.2, flagged=False)
        fr = _make_frame_record(detections=[det])
        ba = _make_branch_a_result()
        rec = Supervisor.combine(ba, fr, branch_b_threshold=10.0)
        assert rec["branch_b"]["persons_detected"] == 1
        assert rec["branch_b"]["persons_flagged"] == 0
        obj = rec["branch_b"]["objects"][0]
        assert obj["detection_id"] == 0
        assert obj["class_name"] == "person"
        assert abs(obj["yolo_confidence"] - 0.80) < 1e-3
        assert abs(obj["branch_b_score"] - 4.2) < 1e-3
        assert obj["branch_b_flagged"] is False

    def test_single_detection_flagged(self):
        from src.suprevisor.supervisor import Supervisor
        det = _make_detection(yolo_conf=0.55, mahalanobis=18.9, flagged=True)
        fr = _make_frame_record(detections=[det])
        ba = _make_branch_a_result()
        rec = Supervisor.combine(ba, fr, branch_b_threshold=10.0)
        assert rec["branch_b"]["persons_flagged"] == 1
        assert rec["branch_b"]["objects"][0]["branch_b_flagged"] is True

    def test_detection_bbox_rounded_integers(self):
        from src.suprevisor.supervisor import Supervisor
        det = _make_detection(x1=10.7, y1=20.3, x2=50.9, y2=120.1)
        fr = _make_frame_record(detections=[det])
        ba = _make_branch_a_result()
        rec = Supervisor.combine(ba, fr, 10.0)
        bbox = rec["branch_b"]["objects"][0]["bbox"]
        assert len(bbox) == 4
        for v in bbox:
            assert isinstance(v, int)

    def test_multiple_detections_mixed_flags(self):
        from src.suprevisor.supervisor import Supervisor
        dets = [
            _make_detection(mahalanobis=3.0, flagged=False),
            _make_detection(mahalanobis=20.0, flagged=True),
            _make_detection(mahalanobis=7.0, flagged=False),
        ]
        fr = _make_frame_record(detections=dets)
        ba = _make_branch_a_result()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert rec["branch_b"]["persons_detected"] == 3
        assert rec["branch_b"]["persons_flagged"] == 1
        ids = [o["detection_id"] for o in rec["branch_b"]["objects"]]
        assert ids == [0, 1, 2]

    def test_outside_odd_passthrough(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result(
            odd_status="OUTSIDE_ODD",
            content_anomaly_score=8.5,
            tau_c=3.0,
        )
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert rec["branch_a"]["odd_status"] == "OUTSIDE_ODD"
        assert abs(rec["branch_a"]["content_anomaly_score"] - 8.5) < 1e-4
        assert rec["branch_a"]["content_anomaly_flag"] is True

    def test_weather_fog_env_not_good(self):
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result(
            weather_class="FOG",
            weather_score=5.5,
            env_status="NOT_GOOD",
        )
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert rec["branch_a"]["weather_class"] == "FOG"
        assert rec["branch_a"]["environment_status"] == "NOT_GOOD"

    def test_error_field_absent_on_valid(self):
        """When valid=True the 'error' key must NOT be present."""
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result(valid=True)
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert "error" not in rec["branch_a"]

    def test_error_field_present_on_failure(self):
        """When valid=False and 'error' is in branch_a, it must be forwarded."""
        from src.suprevisor.supervisor import Supervisor
        ba = _make_branch_a_result(valid=False)
        ba["error"] = "CUDA out of memory"
        fr = _make_frame_record()
        rec = Supervisor.combine(ba, fr, 10.0)
        assert rec["branch_a"]["valid"] is False
        assert rec["branch_a"]["error"] == "CUDA out of memory"

    def test_jsonl_serialisable(self):
        """Combined record must be JSON-serialisable (no numpy types)."""
        from src.suprevisor.supervisor import Supervisor
        det = _make_detection(mahalanobis=12.0, flagged=True)
        fr = _make_frame_record(frame_idx=1, timestamp_ms=100.0, detections=[det])
        ba = _make_branch_a_result()
        rec = Supervisor.combine(ba, fr, 10.0)
        # Must not raise
        json_str = json.dumps(rec)
        parsed = json.loads(json_str)
        assert parsed["frame_id"] == 1


# ---------------------------------------------------------------------------
# 2. BranchAMonitor.score() — schema + type contract with mocked model
# ---------------------------------------------------------------------------

class TestBranchAMonitorSchema:
    """
    BranchAMonitor.score() must return the correct dict schema regardless of
    model outputs.  The model is mocked so no GPU or checkpoint is needed.
    """

    @pytest.fixture
    def monitor(self, tmp_path):
        """Return a BranchAMonitor with all heavy dependencies mocked out."""
        import yaml
        from src.suprevisor.branch_a_monitor import BranchAMonitor

        # Minimal valid config
        cfg = {
            "latent_dim_content": 32,
            "latent_dim_weather": 8,
            "num_weather_classes": 4,
            "backbone_out_channels": 512,
        }
        cfg_path = tmp_path / "branch_a.yaml"
        cfg_path.write_text(yaml.dump(cfg))

        # Fake calibration JSON
        cal = {"tau_c": 3.0, "tau_w": 2.0}
        cal_path = tmp_path / "calibration_thresholds.json"
        cal_path.write_text(json.dumps(cal))

        # Fake checkpoint (empty dict — state_dict patched below)
        ckpt_path = tmp_path / "phase2_best.pt"
        torch.save({"model": {}}, str(ckpt_path))

        # Patch DisentangledVAE and ResNet so nothing real loads
        with (
            patch("src.suprevisor.branch_a_monitor.DisentangledVAE") as MockVAE,
            patch("src.suprevisor.branch_a_monitor.ResNet50FeatureExtractor") as MockBB,
        ):
            # Build mock forward output: (recon, mu_c, logvar_c, mu_w, logvar_w, z, wx_logits)
            B = 1
            mock_vae_instance = MagicMock()
            mock_vae_instance.return_value = (
                torch.zeros(B, 512, 7, 7),          # recon
                torch.zeros(B, 32),                   # mu_c
                torch.zeros(B, 32),                   # logvar_c
                torch.zeros(B, 8),                    # mu_w
                torch.zeros(B, 8),                    # logvar_w
                torch.zeros(B, 32),                   # z
                torch.tensor([[2.0, 1.0, 0.5, 0.2]]),# wx_logits (CLEAR wins)
            )
            MockVAE.from_config.return_value = mock_vae_instance

            mock_bb_instance = MagicMock()
            mock_bb_instance.return_value = torch.zeros(B, 512, 28, 28)
            MockBB.return_value = mock_bb_instance

            monitor = BranchAMonitor(
                checkpoint_path  = ckpt_path,
                calibration_path = cal_path,
                config_path      = cfg_path,
                device           = torch.device("cpu"),
            )
            # Inject the patched models so they survive outside the with block
            monitor.model    = mock_vae_instance
            monitor.backbone = mock_bb_instance

        return monitor

    def _dummy_frame(self) -> np.ndarray:
        """Return a 480×640 BGR uint8 frame."""
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def test_returns_dict(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert isinstance(result, dict)

    def test_required_keys_present(self, monitor):
        required = {
            "odd_status", "content_anomaly_score", "content_threshold",
            "content_anomaly_flag", "weather_class", "weather_score",
            "weather_threshold", "weather_confidence", "environment_status", "valid",
        }
        result = monitor.score(self._dummy_frame())
        assert required.issubset(set(result.keys()))

    def test_valid_true_on_success(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert result["valid"] is True

    def test_odd_status_is_string(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert result["odd_status"] in {"IN_ODD", "OUTSIDE_ODD", "UNKNOWN"}

    def test_weather_class_is_known(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert result["weather_class"] in {"CLEAR", "RAIN", "SNOW", "FOG", "UNKNOWN"}

    def test_environment_status_is_known(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert result["environment_status"] in {"GOOD", "NOT_GOOD", "UNKNOWN"}

    def test_scores_are_floats(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert isinstance(result["content_anomaly_score"], float)
        assert isinstance(result["weather_score"], float)
        assert isinstance(result["weather_confidence"], float)

    def test_thresholds_match_calibration(self, monitor):
        result = monitor.score(self._dummy_frame())
        assert abs(result["content_threshold"] - 3.0) < 1e-6
        assert abs(result["weather_threshold"] - 2.0) < 1e-6

    def test_flag_consistent_with_score(self, monitor):
        """content_anomaly_flag must equal (score > tau_c)."""
        result = monitor.score(self._dummy_frame())
        expected_flag = result["content_anomaly_score"] > result["content_threshold"]
        assert result["content_anomaly_flag"] == expected_flag

    def test_score_on_exception_returns_unknown(self, monitor):
        """If the model throws, score() must return valid=False and UNKNOWN fields."""
        monitor.backbone.side_effect = RuntimeError("forced test error")
        result = monitor.score(self._dummy_frame())
        assert result["valid"] is False
        assert result["odd_status"] == "UNKNOWN"
        assert result["weather_class"] == "UNKNOWN"
        assert result["environment_status"] == "UNKNOWN"
        assert result["content_anomaly_score"] is None
        assert "error" in result

    def test_outside_odd_when_score_exceeds_tau(self, monitor):
        """Force dkl_c > tau_c (3.0) by returning large mu_c."""
        # mu_c with high values → large DKL
        B = 1
        large_mu = torch.full((B, 32), 5.0)
        monitor.model.return_value = (
            torch.zeros(B, 512, 7, 7),
            large_mu,
            torch.zeros(B, 32),          # logvar_c = 0 → exp(0)=1, mu=5 → big DKL
            torch.zeros(B, 8),
            torch.zeros(B, 8),
            torch.zeros(B, 32),
            torch.tensor([[2.0, 1.0, 0.5, 0.2]]),
        )
        result = monitor.score(self._dummy_frame())
        assert result["odd_status"] == "OUTSIDE_ODD"
        assert result["content_anomaly_flag"] is True


# ---------------------------------------------------------------------------
# 3. extract_series() — JSONL parse round-trip
# ---------------------------------------------------------------------------

def _make_jsonl_record(
    frame_id: int,
    ts: float,
    dkl_c: float,
    dkl_w: float,
    tau_c: float = 3.0,
    tau_w: float = 2.0,
    odd_status: str = "IN_ODD",
    env_status: str = "GOOD",
    wx_class: str = "CLEAR",
    b_flag_count: int = 0,
    detections: list | None = None,
) -> dict:
    objects = detections or []
    return {
        "frame_id": frame_id,
        "timestamp": ts,
        "branch_a": {
            "odd_status":             odd_status,
            "content_anomaly_score":  dkl_c,
            "content_threshold":      tau_c,
            "content_anomaly_flag":   dkl_c > tau_c,
            "weather_class":          wx_class,
            "weather_score":          dkl_w,
            "weather_threshold":      tau_w,
            "weather_confidence":     0.90,
            "environment_status":     env_status,
            "valid":                  True,
        },
        "branch_b": {
            "persons_detected": len(objects),
            "persons_flagged":  b_flag_count,
            "threshold":        10.0,
            "objects":          objects,
        },
    }


class TestExtractSeries:
    """plot_supervisor_results.extract_series() must correctly parse JSONL records."""

    def _records(self) -> list:
        return [
            _make_jsonl_record(0, 0.0,  dkl_c=1.0, dkl_w=0.5, odd_status="IN_ODD",      env_status="GOOD"),
            _make_jsonl_record(1, 0.033,dkl_c=4.5, dkl_w=1.2, odd_status="OUTSIDE_ODD", env_status="GOOD"),
            _make_jsonl_record(2, 0.067,dkl_c=2.0, dkl_w=3.5, odd_status="IN_ODD",      env_status="NOT_GOOD",
                               wx_class="RAIN",
                               detections=[
                                   {"detection_id": 0, "class_name": "person",
                                    "bbox": [10,20,50,120], "yolo_confidence": 0.75,
                                    "branch_b_score": 12.0, "branch_b_threshold": 10.0,
                                    "branch_b_flagged": True},
                               ],
                               b_flag_count=1),
        ]

    def test_frame_ids_extracted(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        np.testing.assert_array_equal(s["frame_ids"], [0, 1, 2])

    def test_timestamps_extracted(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert len(s["timestamps"]) == 3

    def test_dkl_c_values(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        np.testing.assert_allclose(s["dkl_c"], [1.0, 4.5, 2.0])

    def test_dkl_w_values(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        np.testing.assert_allclose(s["dkl_w"], [0.5, 1.2, 3.5])

    def test_tau_c_is_nanmean_of_thresholds(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert abs(s["tau_c"] - 3.0) < 1e-6

    def test_odd_flags(self):
        """Frame 1 is OUTSIDE_ODD → flag=1; frames 0,2 → flag=0."""
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert s["odd_flags"][0] == 0
        assert s["odd_flags"][1] == 1
        assert s["odd_flags"][2] == 0

    def test_env_flags(self):
        """Frame 2 is NOT_GOOD → flag=1; frames 0,1 → flag=0."""
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert s["env_flags"][2] == 1
        assert s["env_flags"][0] == 0

    def test_b_flag_counts(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        np.testing.assert_array_equal(s["b_flag_counts"], [0, 0, 1])

    def test_b_scores_flat_array(self):
        """Frame 2 has one detection with score 12.0."""
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert len(s["b_scores"]) == 1
        assert abs(s["b_scores"][0] - 12.0) < 1e-4

    def test_b_flagged_array(self):
        from scripts.plot_supervisor_results import extract_series
        s = extract_series(self._records())
        assert len(s["b_flagged"]) == 1
        assert s["b_flagged"][0] is True

    def test_no_detections_empty_scores(self):
        from scripts.plot_supervisor_results import extract_series
        records = [_make_jsonl_record(0, 0.0, 1.0, 0.5)]
        s = extract_series(records)
        assert len(s["b_scores"]) == 0
        assert len(s["b_flagged"]) == 0


# ---------------------------------------------------------------------------
# 4. Pipeline integration — fake JSONL file → plot_summary stats
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    """
    End-to-end: build fake supervisor JSONL → write to tmp file →
    load with load_jsonl → extract_series → plot_summary stats.
    Verifies that percentages are computed correctly with known ground truth.
    """

    @pytest.fixture
    def fake_jsonl(self, tmp_path) -> Path:
        records = [
            # 2 OUTSIDE_ODD frames
            _make_jsonl_record(0, 0.0,  dkl_c=5.0, dkl_w=0.5, odd_status="OUTSIDE_ODD"),
            _make_jsonl_record(1, 0.033,dkl_c=6.0, dkl_w=0.8, odd_status="OUTSIDE_ODD"),
            # 3 IN_ODD frames, 1 NOT_GOOD
            _make_jsonl_record(2, 0.067,dkl_c=1.0, dkl_w=3.5, odd_status="IN_ODD",
                               env_status="NOT_GOOD", wx_class="FOG"),
            _make_jsonl_record(3, 0.100,dkl_c=0.8, dkl_w=0.3, odd_status="IN_ODD"),
            _make_jsonl_record(4, 0.133,dkl_c=1.2, dkl_w=0.4, odd_status="IN_ODD"),
        ]
        path = tmp_path / "supervisor_test.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        return path

    def test_load_jsonl_count(self, fake_jsonl):
        from scripts.plot_supervisor_results import load_jsonl
        records = load_jsonl(fake_jsonl)
        assert len(records) == 5

    def test_outside_odd_percentage(self, fake_jsonl):
        from scripts.plot_supervisor_results import load_jsonl, extract_series
        records = load_jsonl(fake_jsonl)
        s = extract_series(records)
        ood_pct = 100 * float(np.nansum(s["odd_flags"] == 1)) / len(s["frame_ids"])
        assert abs(ood_pct - 40.0) < 1e-6  # 2/5 = 40%

    def test_not_good_percentage(self, fake_jsonl):
        from scripts.plot_supervisor_results import load_jsonl, extract_series
        records = load_jsonl(fake_jsonl)
        s = extract_series(records)
        env_pct = 100 * float(np.nansum(s["env_flags"] == 1)) / len(s["frame_ids"])
        assert abs(env_pct - 20.0) < 1e-6  # 1/5 = 20%

    def test_summary_runs_without_error(self, fake_jsonl, tmp_path):
        """plot_summary() must run to completion and produce a .png."""
        from scripts.plot_supervisor_results import load_jsonl, extract_series, plot_summary
        records = load_jsonl(fake_jsonl)
        s = extract_series(records)
        out = tmp_path / "summary.png"
        plot_summary([s], ["test_run"], out, dpi=72)
        assert out.exists()
        assert out.stat().st_size > 1000  # non-empty PNG

    def test_timeline_runs_without_error(self, fake_jsonl, tmp_path):
        """plot_timeline() must run to completion and produce a .png."""
        from scripts.plot_supervisor_results import load_jsonl, extract_series, plot_timeline
        records = load_jsonl(fake_jsonl)
        s = extract_series(records)
        out = tmp_path / "timeline.png"
        plot_timeline(s, "test_run", out, dpi=72)
        assert out.exists()
        assert out.stat().st_size > 1000

    def test_full_record_roundtrip(self, fake_jsonl):
        """
        Records written as JSON must round-trip through load_jsonl and
        extract_series without losing DKL values.
        """
        from scripts.plot_supervisor_results import load_jsonl, extract_series
        records = load_jsonl(fake_jsonl)
        s = extract_series(records)
        # Known dkl_c values from fixture: [5.0, 6.0, 1.0, 0.8, 1.2]
        expected = [5.0, 6.0, 1.0, 0.8, 1.2]
        np.testing.assert_allclose(s["dkl_c"], expected, rtol=1e-5)
