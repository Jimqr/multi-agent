from app.backends.fake import FakeBackend
from app.backends.schemas import ChangeSet, canonical_json


def test_fake_output_is_deterministic():
    assert canonical_json(FakeBackend().implement(0)) == canonical_json(
        FakeBackend().implement(0)
    )


def test_fake_changes_revalidate_against_contract():
    changes = FakeBackend().implement(1)
    assert ChangeSet.model_validate(changes.model_dump()) == changes


def test_first_attempt_differs_from_retry():
    assert canonical_json(FakeBackend().implement(0)) != canonical_json(
        FakeBackend().implement(1)
    )


def test_review_approves_complete_changeset():
    b = FakeBackend()
    assert b.review(b.implement(1)).verdict == "approve"