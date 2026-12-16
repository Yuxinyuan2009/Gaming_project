"""Check candidate generation and batch-invariant decision streams."""
import unittest

import numpy as np
import torch

from stage2 import Model, choose, describe, distinct, environment, observe, seeds, uniforms


class StageTwoTest(unittest.TestCase):
    def test_random_stream_does_not_depend_on_batch(self):
        scene = seeds("pilot",0,8)
        seats = np.arange(8)%4
        before = uniforms(scene[:,2],seats,9)
        order = [6,3,1]
        after = uniforms(scene[order,2],seats[order],9)
        np.testing.assert_array_equal(before[order],after)
        self.assertFalse(np.array_equal(after,uniforms(scene[order,2],seats[order],9,purpose=5)))

    def test_no_history_and_lowest_price(self):
        env = environment(4)
        obs = env.reset_sparse(seed_pairs=[(45,67)]*4)
        modified = dict(obs,floor=np.full_like(obs["floor"],10**9))
        modified["items"] = obs["items"].copy()
        modified["items"][:,7] = 123
        seats = np.array([0,5,10,15])
        a,b = observe(obs,seats),observe(modified,seats)
        self.assertNotIn("floor",a)
        for name in a:
            torch.testing.assert_close(a[name],b[name])
        state = Model.memory(4)
        data = describe(a,state,np.zeros(4),np.ones(4),np.ones(4,dtype=int),
                        np.full(4,500000),5)
        bids = data["bids"]
        self.assertTrue(np.all(bids[:,0]==0))
        self.assertTrue(np.all(bids[:,1]==1))
        self.assertTrue(np.all(bids[:,-2]==0))
        prediction = np.ones_like(bids)*.25
        cols = choose(bids,prediction,distinct(bids),0)
        self.assertTrue(np.all(bids[np.arange(4),cols]==1))
        self.assertTrue(np.all(choose(bids,prediction,distinct(bids),250000)==0))

    def test_all_pass_and_round6_ties(self):
        env = environment(3)
        env.reset_sparse(seed_pairs=[(12,34)]*3)
        for turn in range(9):
            action = np.full((3,4),turn%2,np.int64)
            _,_,done,_ = env.step_sparse(action)
            self.assertFalse(done.any())
        action = np.array([[0,0,0,0],[1,1,1,1],[2,2,1,1]],dtype=np.int64)
        obs,reward,done,_ = env.step_sparse(action)
        np.testing.assert_array_equal(done,[True,False,False])
        self.assertEqual(reward[0,0],-20000)
        self.assertEqual(obs["minimum"][2,0],2)
        _,reward,done,metrics = env.step_sparse(np.array([[0]*4,[1]*4,[3,2,0,0]],dtype=np.int64))
        self.assertTrue(done.all())
        np.testing.assert_array_equal(metrics["winner"][1:],[-1,0])
        self.assertEqual(reward[1,0],-20000)


if __name__=="__main__":
    unittest.main()
