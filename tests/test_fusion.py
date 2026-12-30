import pytest
from fusion.weighted_fusion import fuse_scores


def test_unavailable():
    assert fuse_scores()["score"] is None


def test_missing_modality():
    assert fuse_scores(.8,None)["status"]=="single_modality"


def test_fused_and_conflict():
    result=fuse_scores(.8,.2)
    assert result["score"]==pytest.approx(.5)
    assert result["disagreement"]


@pytest.mark.parametrize("score",[float("nan"),float("inf"),-1,1.5])
def test_invalid_scores(score):
    with pytest.raises(ValueError):
        fuse_scores(score,.3)
