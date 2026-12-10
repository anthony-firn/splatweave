"""Phase 4's test on c5's records (plan, section 7). Needs `calibrate.py features` to have run (its numbers are cached
outside the repository); skipped otherwise. Reads c5 only.

  at most 5% of keeps set aside (stages 2-5, leave-one-clip-out; stage 1 is c5's edge rule, reported apart);
  the catch rate on retires and on the owner's set-asides, reported against the .865 AUC;
  the rear check passes on v324-like views."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swjudge import c5 as C5  # noqa: E402
from swjudge import features as FE  # noqa: E402

RECORDS = FE.work() / 'records.json'
pytestmark = pytest.mark.skipif(not RECORDS.exists() or not (C5.root() / 'orbit/judge.jsonl').exists(),
                                reason='no c5 records or no cached numbers (run calibrate.py features)')


@pytest.fixture(scope='module')
def result(tmp_path_factory):
    from swjudge import report as RP
    _, test = RP.main(json.loads(RECORDS.read_text()), tmp_path_factory.mktemp('judge'))
    return test


def test_dinov2_reference_reproduces_c5s_logged_likeness(result):
    assert result['dino_matches_logged_same_hero_max_abs'] <= 2e-3


def test_at_most_5_percent_of_keeps_set_aside(result):
    rate = result['keeps_set_aside_stages_2_5'] / result['keeps_passing_stage1']
    print(f"\nkeeps set aside, stages 2-5: {result['keeps_set_aside_stages_2_5']}/{result['keeps_passing_stage1']} ({rate:.1%}); "
          f"all stages with c5's edge rule: {result['keeps_set_aside_all_stages']}/{result['keeps']}")
    assert rate <= .05


def test_catch_rate_reported_against_the_baseline(result):
    print(f"\nretires caught {result['retires_caught']}/{result['retires']}, owner set-asides {result['hand_caught']}/{result['hand']}; "
          f"AUC keep vs retire: likeness shortfall {result['unlike_auc_keep_vs_retire']}, stages 2-4 logistic "
          f"{result['stages_2_4_logistic_auc_keep_vs_retire']}, against c5's logged four {result['baseline_auc_keep_vs_retire']} (plan: .865)")
    assert result['retires_caught'] / result['retires'] > .5
    assert result['unlike_auc_keep_vs_retire'] > .865


def test_rear_check(result):
    print('\n', result['rear_check'])
    assert result['rear_check']['passes']


def test_online_priors_keep_the_budget(result):
    """the general preset (no rule tuned to one object), alone and learning online, sets aside at most 5% of keeps"""
    on = result['online']
    print('\n', {k: v for k, v in on.items()})
    for k, v in on.items():
        if k.startswith(('a new object', 'general priors')):
            assert v['keeps_set_aside_stages_2_5'] / result['keeps_passing_stage1'] <= .05, k
