"""Check the payoff boundary, latent candidate ordering and incumbent parity."""
import unittest

import numpy as np

from strengthen import (MAX_BID, action_features, cases, choose, candidates, decision,
                        environment, event4, play, positions, predict)


class StrengthenTest(unittest.TestCase):
    def test_fourth_round_strict_boundaries_and_tiebreak(self):
        env = environment(7)
        env.reset_sparse(seed_pairs=[(42,77)]*7)
        for step in range(7):
            acts = np.full((7,4),step%2,dtype=np.int64)
            _,_,done,_ = env.step_sparse(acts)
            self.assertFalse(done.any())
        amounts = np.array([900000, 909091, 1100000, 1100001, 0, 0, 0])
        bids = np.column_stack((amounts,[1000000]*6+[0],[800000]*4+[1000000]*2+[0],
                               [600000]*6+[0]))
        self.assertEqual(event4(amounts[:,None],bids,np.zeros(7,int))[:,0].tolist(),[1,2,2,0,3,3,3])
        _,_,done,m = env.step_sparse(bids)
        self.assertEqual(done.tolist(),[True,False,False,True,False,False,True])
        self.assertEqual(m["winner"][[0,3,6]].tolist(),[1,0,-1])
        env.step_sparse(np.zeros((7,4),dtype=np.int64))
        _,_,done,_ = env.step_sparse(np.array([[0]*4,[7,7,1,1],[5,5,1,1],[0]*4,
                                              [0,7,7,1],[0,5,5,1],[0]*4],dtype=np.int64))
        self.assertEqual(done.tolist(),[True,False,False,True,False,False,True])
        _,reward,done,m = env.step_sparse(np.array([[0]*4,[8,7,0,0],[5,5,0,0],[0]*4,
                                                   [0,8,7,0],[0,5,5,0],[0]*4],dtype=np.int64))
        self.assertTrue(done.all())
        self.assertEqual(m["winner"][[1,2,4,5]].tolist(),[0,-1,1,-1])
        self.assertEqual(reward[2,0],-20000)

    def test_candidate_order_and_fifth_round_pass(self):
        original = np.array([[100, 99, 101, 90, 100, 0]])
        scores = np.array([[0, .1, .1, .2, .8, .2]])
        for order in ([0,1,2,3,4,5],[0,5,4,2,1,3]):
            permutation = np.array(order)
            amounts = original[:,permutation]
            picked = choose(dict(amounts=amounts),scores[:,permutation],0)
            self.assertEqual(amounts[0,picked[0]],90)
        self.assertTrue(any(b>0 for b in candidates(5,100,0,1,MAX_BID,90)))
        self.assertEqual(set(candidates(5,0,0,1,MAX_BID,90)),{0})
        self.assertIn(1,candidates(4,0,0,1,MAX_BID,0))

    def test_incumbent_decision_and_terminal_rewards_match(self):
        seeds = cases("pilot","mixed")[:40]
        seats = np.arange(40)%4
        expected = play("mixed",seeds,seats,{})
        env = environment(len(seats))
        obs = env.reset_sparse(seed_pairs=seeds[:,:2].tolist())
        layout = positions("mixed",seats)
        layout["learned-round5"] = layout.pop("target")
        memory = np.zeros(len(seats),bool)
        net = np.zeros(len(seats),int)
        for step,acts in enumerate(expected["tape"].transpose(1,0,2)):
            decided,_ = decision(obs,layout,seeds,step,seats,memory,{})
            np.testing.assert_array_equal(acts,decided)
            obs,reward,done,_ = env.step_sparse(decided)
            net += reward[np.arange(len(seats)),seats]
        self.assertTrue(done.all())
        np.testing.assert_array_equal(expected["net"],net)

    def test_score_is_invariant_to_candidate_order(self):
        rng = np.random.default_rng(117)

        def layer(inputs, outputs):
            return rng.normal(size=(inputs,outputs)), rng.normal(size=outputs)

        net = dict(mode="decompose",xm=np.zeros(48),xs=np.ones(48),am=np.zeros(9),
                   state=[layer(48,64),layer(64,32)],
                   head=[layer(41,32),layer(32,16),layer(16,5)], **{"as":np.ones(9)})
        state = rng.normal(size=(2,48))
        bids = np.array([[0,90,100,110],[100,0,110,120]])
        estimate = np.ones(2)*100
        high = np.array([92,0])
        features = action_features(bids,estimate,high)
        order = [0,3,1,2]
        scores = predict(net,state,features,bids)
        shuffled = predict(net,state,features[:,order],bids[:,order])
        np.testing.assert_allclose(scores[:,order],shuffled)

    def test_unpublished_history_and_floor_are_ignored(self):
        seeds = cases("pilot","mixed")[:40]
        seats = np.arange(40)%4
        expected = play("mixed",seeds,seats,{})
        env = environment(len(seats))
        obs = env.reset_sparse(seed_pairs=seeds[:,:2].tolist())
        for acts in expected["tape"][:,:9].transpose(1,0,2):
            obs,_,_,_ = env.step_sparse(acts.copy())
        layout = positions("mixed",seats)
        memory = np.zeros(len(seats),bool)
        before, captured = decision(obs,layout,seeds,9,seats,memory,{})
        self.assertIsNotNone(captured)
        changed = dict(obs,floor=np.full_like(obs["floor"],10**9),bids=obs["bids"].copy())
        changed["bids"][:,:,4,:] = 10**9
        after, perturbed = decision(changed,layout,seeds,9,seats,memory,{})
        np.testing.assert_array_equal(before,after)
        for key in ("x","amounts"):
            np.testing.assert_array_equal(captured[key],perturbed[key])


if __name__=="__main__":
    unittest.main()
