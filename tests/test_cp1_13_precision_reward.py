import torch
from falcon_g1.cp1_13_precision_reward import precision_reward_terms

def score(actual, command):
    total,_,_=precision_reward_terms(torch.tensor([actual],dtype=torch.float32),torch.tensor([command],dtype=torch.float32),torch.zeros(1,3))
    return float(total[0])

def test_signed_direction_and_exact_ordering():
    for cmd in (0.2,-0.2):
        c=[cmd,0,0]
        exact=score(c,c); zero=score([0,0,0],c); opposite=score([-cmd,0,0],c)
        assert exact > zero > opposite

def test_exact_beats_scaled_and_cross_drift():
    c=[0.2,0,0]
    exact=score(c,c); half=score([0.1,0,0],c); double=score([0.4,0,0],c); five=score([1.0,0,0],c)
    assert exact > half and exact > double and exact > five
    assert score([0.2,0.2,0],c) < exact

def test_stand_is_better_than_early_fall_proxy():
    assert score([0,0,0],[0,0,0]) > score([0.5,0.5,0.5],[0,0,0])

def test_step_dt_applies_to_episode_increment():
    total,terms,next_i=precision_reward_terms(torch.tensor([[0.2,0,0]]),torch.tensor([[0.2,0,0]]),torch.zeros(1,3),dt=0.005)
    assert torch.allclose(next_i, torch.zeros_like(next_i))
    assert torch.isfinite(total).all() and torch.isfinite(sum(terms.values())).all()
