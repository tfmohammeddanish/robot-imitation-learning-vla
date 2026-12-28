import unittest
import tempfile
from pathlib import Path
import numpy as np
from robot_learning.env import Tabletop, extract_features, LANGUAGE
from robot_learning.policy import Policy
from robot_learning.run import collect

class Tests(unittest.TestCase):
    def test_expert_completes_both_embodiments_all_tasks(self):
        rng=np.random.default_rng(42)
        for e in (0,1):
            for t in range(4):
                env=Tabletop(e)
                for _ in range(10):
                    obs=env.reset(rng,t)
                    self.assertEqual(obs["instruction"],LANGUAGE[t])
                    self.assertEqual(extract_features(obs).shape,(14,))
                    for s in range(50):
                        obs,done=env.step(env.expert())
                        if done: break
                    self.assertTrue(env.success)
    def test_dataset_seed_reproducibility(self):
        a,b=collect(8,21),collect(8,21)
        for k in a: np.testing.assert_array_equal(a[k],b[k])
    def test_policy_action_range(self):
        env=Tabletop();x=extract_features(env.reset(np.random.default_rng(0)))
        self.assertIn(Policy(len(x)).act(x),range(6))
    def test_checkpoint_roundtrip(self):
        model=Policy(14)
        x=np.ones((4,14), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"policy.npz"
            model.save(path)
            restored=Policy.load(path)
            np.testing.assert_array_equal(model.logits(x),restored.logits(x))
    def test_illegal_action(self):
        env=Tabletop();env.reset(np.random.default_rng(0))
        with self.assertRaises(ValueError):env.step(8)
if __name__=="__main__":unittest.main()
