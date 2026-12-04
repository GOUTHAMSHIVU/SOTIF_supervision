"""
supervisor.py
-------------
Stateless per-frame combiner for the SOTIF supervisor.

Takes Branch A result (from BranchAMonitor.score) and Branch B result
(from PersonMonitorRunner.process_frame) and produces one structured record
per frame matching the spec JSON schema.

No temporal smoothing, no cross-branch fusion logic, no safety decisions.
Both branches remain independent — the supervisor simply collates their
outputs into a single record.
"""

from __future__ import annotations

from src.monitor.runner import FrameRecord


class Supervisor:
    """
    Stateless combiner.  Holds no model state.

    Usage
    -----
        supervisor = Supervisor()
        record = supervisor.combine(branch_a_result, frame_record, branch_b_threshold)
    """

    @staticmethod
    def combine(
        branch_a: dict,
        frame_record: FrameRecord,
        branch_b_threshold: float,
    ) -> dict:
        """
        Combine Branch A and Branch B outputs into the supervisor spec record.

        Parameters
        ----------
        branch_a            : dict from BranchAMonitor.score()
        frame_record        : FrameRecord from PersonMonitorRunner.process_frame()
        branch_b_threshold  : calibrated Branch B Mahalanobis threshold

        Returns
        -------
        dict matching the spec JSON schema.

        Schema
        ------
        {
          "frame_id"  : int,
          "timestamp" : float,         # seconds
          "branch_a"  : { ... },
          "branch_b"  : { "persons_detected", "persons_flagged",
                          "threshold", "objects": [...] }
        }
        """
        # ── Branch B per-object records ───────────────────────────────────────
        objects = []
        for det_id, det in enumerate(frame_record.detections):
            objects.append({
                "detection_id":      det_id,
                "class_name":        "person",
                "bbox":              [
                    round(det.x1), round(det.y1),
                    round(det.x2), round(det.y2),
                ],
                "yolo_confidence":   round(float(det.yolo_conf), 4),
                "branch_b_score":    round(float(det.mahalanobis), 4),
                "branch_b_threshold": round(float(branch_b_threshold), 4),
                "branch_b_flagged":  bool(det.flagged),
            })

        return {
            "frame_id":  frame_record.frame_idx,
            "timestamp": round(frame_record.timestamp_ms / 1000.0, 3),

            "branch_a": {
                # ODD / domain
                "odd_status":            branch_a["odd_status"],
                "content_anomaly_score": branch_a["content_anomaly_score"],
                "content_threshold":     branch_a["content_threshold"],
                "content_anomaly_flag":  branch_a["content_anomaly_flag"],
                # Weather / environment
                "weather_class":         branch_a["weather_class"],
                "weather_score":         branch_a["weather_score"],
                "weather_threshold":     branch_a["weather_threshold"],
                "weather_confidence":    branch_a.get("weather_confidence"),
                "environment_status":    branch_a["environment_status"],
                # Validity
                "valid":                 branch_a.get("valid", False),
                # Error field present only on failure (omit if None)
                **( {"error": branch_a["error"]}
                    if not branch_a.get("valid") and "error" in branch_a
                    else {} ),
            },

            "branch_b": {
                "persons_detected": frame_record.n_person_predictions,
                "persons_flagged":  frame_record.n_flagged,
                "threshold":        round(float(branch_b_threshold), 4),
                "objects":          objects,
            },
        }
