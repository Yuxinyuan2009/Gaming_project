"""Checks for PPO replay and arena inference inputs."""
import unittest

import numpy as np
import torch

from train import AuctionEnvironment, Model, observe


class TrainingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)
        self.env = AuctionEnvironment(8)
        self.observations = self.env.reset_sparse(seed_pairs=[(i,i+100) for i in range(8)])
        self.seats = np.arange(32)
        self.model = Model("E")

    def test_policy_replays_latent_action_with_same_log_probability(self):
        batch = observe(self.observations,self.seats)
        self.assertNotIn("floor",batch)
        self.assertTrue((batch["items"][:,7] == 0).all())
        state = Model.memory(32)
        action, state_after, latent, logp, *_ = self.model(batch,state)
        replayed_action, _, _, replayed_logp, *_ = self.model(batch,state,latent)
        torch.testing.assert_close(replayed_action,action)
        torch.testing.assert_close(replayed_logp,logp)
        tools = action > 0
        self.assertTrue(batch["dense"][tools,14+action[tools]].bool().all())

        obs, _, _, _ = self.env.step_sparse(action.numpy().reshape(8,4))
        bidding = observe(obs,self.seats)
        bids, _, latent, logp, *_ = self.model(bidding,state_after)
        self.assertTrue(((bids == 0) | ((bids >= bidding["minimum"]) & (bids <= 10**9))).all())
        torch.testing.assert_close(self.model(bidding,state_after,latent)[3],logp)

    def test_sparse_owner_pooling_matches_individual_inference(self):
        batch = observe(self.observations,self.seats)
        value = self.model(batch,Model.memory(32))[5]
        for seat in (0,7,31):
            item = observe(self.observations,np.array([seat]))
            individual = self.model(item,Model.memory(1))[5]
            torch.testing.assert_close(value[seat:seat+1],individual)


if __name__ == "__main__":
    unittest.main()
