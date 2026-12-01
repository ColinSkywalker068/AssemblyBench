import pytest

from assemblybench.validation.weld_trial import fixture_bundle, perform_trial


@pytest.mark.parametrize("order", [((0, 1), (2, 3)), ((2, 3), (0, 1))])
def test_native_mates_merge_transport_detach_and_reassemble(tmp_path, order):
    report = perform_trial(fixture_bundle(tmp_path), order)
    attached = [tuple(event["ids"]) for event in report["events"] if event["event"] == "attached"]
    assert attached == [*order, (1, 2), (1, 2)]
    assert [event["ids"] for event in report["events"] if event["event"] == "detached"] == [[1, 2]]
    assert report["phases"][-1]["physical_success"]
    assert report["phases"][-1]["geometric_success"]


def test_native_contact_at_wrong_orientation_stays_unbonded(tmp_path):
    report = perform_trial(fixture_bundle(tmp_path), ((0, 1),), wrong=True)
    assert report["phases"][-1]["fragment_contact_samples"] > 0
    assert report["events"] == ()
