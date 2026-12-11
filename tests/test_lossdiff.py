from train_doctor.lossdiff import diff


def ev(losses, samples=32):
    return {"loss": [[i, v] for i, v in enumerate(losses)], "samples_by_step": [samples] * len(losses)}


def test_identical_prefix_counts_as_identical():
    a = ev([2.0 - 0.01 * i for i in range(40)])
    b = ev([2.0 - 0.01 * i for i in range(55)])  # ran longer in the same time window
    assert diff(a, b, 0.05)["status"] == "identical"


def test_small_noise_is_within_tolerance():
    base = [2.0 - 0.02 * i for i in range(50)]
    cand = [v * (1.02 if i % 2 else 0.98) for i, v in enumerate(base)]
    out = diff(ev(base), ev(cand), 0.05)
    assert out["status"] == "within tolerance"
    assert out["mean_rel_diff"] < 0.02


def test_shifted_curve_is_outside_tolerance():
    base = [2.0 - 0.02 * i for i in range(50)]
    cand = [v * 1.3 for v in base]
    assert diff(ev(base), ev(cand), 0.05)["status"] == "outside tolerance"


def test_alignment_on_samples_for_batch_size_change():
    # candidate uses twice the batch: its step i covers the samples of baseline steps 2i and 2i+1
    base = [3.0 - 0.01 * i for i in range(80)]
    cand = [3.0 - 0.01 * (2 * i + 1) for i in range(40)]
    out = diff(ev(base, 32), ev(cand, 64), 0.05)
    assert out["axis"] == "samples"
    assert out["mean_rel_diff"] < 0.01


def test_missing_loss_is_unavailable():
    assert diff({"loss": []}, ev([1.0, 0.9]), 0.05)["status"] == "unavailable"


def test_sparse_steps_survive_fallback_when_one_run_has_samples():
    early = {"loss": [[1, 1.0], [4, 0.9], [7, 0.8]], "samples_by_step": [32] * 25}
    late = {"loss": [[18, 1.0], [21, 0.9], [24, 0.8]]}
    for base, candidate in [(early, late), (late, early)]:
        check = diff(base, candidate, 0.05)
        assert check["axis"] == "step"
        assert check["status"] == "unavailable"
    matched = diff(early, {"loss": early["loss"]}, 0.05)
    assert matched["axis"] == "step"
    assert matched["status"] == "identical"


def test_short_spike_is_visible_even_after_loss_recovers():
    baseline = [1.0] * 60
    candidate = baseline.copy()
    candidate[30] = 2.0
    same = diff(ev(baseline), ev(baseline), 0.05)
    recovered = diff(ev(baseline), ev(candidate), 0.05)
    assert same["status"] == "identical" and same["max_rel_diff"] == 0
    assert recovered["status"] == "within tolerance"
    assert recovered["mean_rel_diff"] < 0.02
    assert recovered["max_rel_diff"] > 0.19
    assert recovered["final_rel_diff"] == 0


def test_compare_prints_peak_difference_without_changing_the_verdict(tmp_path, monkeypatch, capsys):
    from train_doctor import api
    from train_doctor.cli import main

    losses = [1.0] * 60
    spiked = losses.copy()
    spiked[30] = 2.0
    result = diff(ev(losses), ev(spiked), 0.05)
    monkeypatch.setattr(
        api,
        "compare",
        lambda *args, **kwargs: {
            "decision": "no proven win",
            "root": str(tmp_path),
            "loss_check": dict(result, pair=2),
        },
    )
    main(["compare", "--baseline", "python original.py", "--candidate", "python candidate.py"])
    stdout = capsys.readouterr().out
    assert "loss check: within tolerance" in stdout
    assert "largest smoothed point difference in pair 2: 20.00%" in stdout

    from train_doctor.report import render_compare

    report = {
        "commands": {"baseline": ["python", "original.py"], "candidate": ["python", "candidate.py"]},
        "loss_check": dict(result, pair=2, pairs_checked=4),
    }
    markdown = render_compare(report)
    assert "Largest smoothed point difference: 20.0%" in markdown
    assert "tolerance verdict uses the mean and final differences" in markdown
    del report["loss_check"]["max_rel_diff"]
    assert "Largest smoothed point difference" not in render_compare(report)


def test_compare_prints_why_the_loss_evidence_is_unavailable(tmp_path, capsys, monkeypatch):
    from train_doctor import api
    from train_doctor.cli import main

    result = diff(ev([1.0, 0.9]), ev([1.0, float("nan")]), 0.05)
    monkeypatch.setattr(
        api,
        "compare",
        lambda *args, **kwargs: {
            "decision": "inconclusive",
            "root": str(tmp_path),
            "loss_check": dict(result, pair=3),
        },
    )
    main(["compare", "--baseline", "python original.py", "--candidate", "python candidate.py"])
    assert "loss evidence in pair 3: the candidate run recorded a non-finite loss" in capsys.readouterr().out


def test_non_finite_loss_cannot_produce_a_tolerance_result():
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        clean = ev([1.0, 0.9, 0.8])
        bad = ev([1.0, bad_value, 0.8])
        baseline = diff(bad, clean, 0.05)
        assert baseline["status"] == "unavailable"
        assert baseline["reason"] == "the baseline run recorded a non-finite loss"
        candidate = diff(clean, bad, 0.05)
        assert candidate["status"] == "unavailable"
        assert candidate["reason"] == "the candidate run recorded a non-finite loss"
        assert "mean_rel_diff" not in candidate
