"""Standalone CPU checks with toy draws. No access to source pixels or models."""
import numpy as np
import pytest
from research.btnet_boundary_review import direct_draw,losses


def test_lost_recovered_and_joint_failures():
    good=np.array([[1,1,1,0,1,0,0,1],[0,1,0,1,1,1,0,1]],bool)
    high=np.array([[1,1,1,1,0,0,0,1],[1,0,0,1,1,1,0,1]],bool)
    assert losses(good,high)==dict(lost=3,gained=3,lost_rank_only=1,lost_threshold_only=1,
        lost_both=1,gained_rank_only=1,gained_threshold_only=1,gained_both=1)


@pytest.mark.parametrize("cap",[0,1,2,3,4,5,6])
def test_repeated_scores_are_not_split(cap):
    x=np.array([[1,1,2,3,5,5,6],[2,3,3,4,4,6,6]],float)
    n,cutoff=direct_draw(x,cap)
    by_arm=[{int((v>t).sum()) for t in v} for v in x]
    nmax=max(set(range(cap+1))&by_arm[0]&by_arm[1])
    assert n==nmax and ((x>cutoff[:,None]).sum(1)==n).all()


def test_zero_only_when_both_tied():
    n,levels=direct_draw(np.zeros((2,15)),10)
    assert n==0 and (levels==0).all()
