"""Synthetic unit fixtures only; these are not experimental results."""
import copy
import unittest
from .assess_winrate import assess


def fixture():
    rows=[]
    for seed,delta in [(11,-2),(12,0),(13,4)]:
        for repeat in range(3):
            for method in ['candidate','always_llm']:
                rows.append(dict(seed=seed,repeat=repeat,method=method,t=600,
                    burned_cells=100+(delta if method=='candidate' else 0),run_seed=f'{seed}/{repeat}',
                    environment_version='unit_fixture',planner_protocol_sha256='fixture',
                    latency_config_sha256='fixture',time_protocol_sha256='fixture',
                    checkpoint_sha256=method,controller_config_sha256=method))
    return rows


class WinrateTests(unittest.TestCase):
    def test_scene_is_unit_and_ties_are_not_wins(self):
        out=assess(fixture(),[11,12,13])
        self.assertEqual(out['wins'],1);self.assertEqual(out['ties'],1)
        self.assertEqual(out['scene_count'],3);self.assertEqual(out['total_episodes'],18)
        self.assertEqual(out['win_rate'],1/3)

    def test_missing_or_duplicate_pair_rejected(self):
        for rows in [fixture()[:-1],fixture()+[fixture()[0]]]:
            with self.assertRaises(ValueError):assess(rows,[11,12,13])

    def test_changed_protocol_or_unpaired_rng_rejected(self):
        for field in ['planner_protocol_sha256','time_protocol_sha256','checkpoint_sha256',
                      'controller_config_sha256','run_seed']:
            rows=copy.deepcopy(fixture());rows[0][field]='different'
            with self.assertRaises(ValueError):assess(rows,[11,12,13])


if __name__=='__main__':unittest.main()
