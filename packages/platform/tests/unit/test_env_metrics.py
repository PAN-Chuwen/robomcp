from robomcp_platform.runner import env_metrics


def test_old_logs_without_events_or_poses_give_zeros():
    log = [{"kind": "episode"}, {"kind": "step", "observation": {"ok": True}, "truth": {}}]
    m = env_metrics(log)
    assert m["failures"] == {} and m["contact_steps"] == 0 and m["gripper_path_m"] == 0.0


def test_failure_codes_contacts_and_gripper_path():
    header = {"kind": "episode", "pose_bodies": ["base", "gripper"]}
    frame = lambda t, x: [t, 0, 0, 0, 1, 0, 0, 0, x, 0, 0.1, 1, 0, 0, 0]  # noqa: E731
    steps = [
        {"kind": "step", "observation": {"ok": False, "error": "blocked"},
         "events": {"contacts": [{"arm": "wrist", "other": "wall", "steps": 40, "peak_n": 3.5}],
                    "ik_residual_mm": 1.2, "tracking_error_rad": 0.3},
         "poses": [frame(0.0, 0.1), frame(0.04, 0.13)]},
        {"kind": "step", "observation": {"ok": False, "blocked": True, "error": "gate_blocked"},
         "poses": [frame(0.08, 0.17)]},
        {"kind": "step", "observation": "<Image>"},
    ]
    m = env_metrics([header, *steps])
    assert m["failures"] == {"blocked": 1, "gate_blocked": 1} and m["blocked_actions"] == 1
    assert (m["contact_steps"], m["peak_contact_n"], m["contacts_with"]) == (40, 3.5, ["wall"])
    assert m["max_tracking_error_rad"] == 0.3 and m["gripper_path_m"] == 0.07 and m["sim_seconds"] == 0.08
