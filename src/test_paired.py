"""Numerical checks independent of the training queue."""
import unittest
import torch
from paired import consistency

class LossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.z=torch.randn(2,3,18,20,requires_grad=True)
        self.q=torch.randn_like(self.z,requires_grad=True)
        self.x=torch.rand(2,18,20,3)
        self.y=torch.randint(0,3,(2,18,20))
        self.y[:,0]=255

    def loss(self,w):
        return consistency(self.z,self.q,self.x,self.x.square(),self.y,w)

    def test_stop_gradient_and_ignore(self):
        for w in (False,True):
            self.q.grad=None
            self.loss(w).backward()
            self.assertIsNone(self.z.grad)
            self.assertEqual(self.q.grad[:,:,0].abs().sum().item(),0)
            self.assertTrue(self.q.grad.abs().sum()>0)

    def test_zero(self):
        self.q=self.z
        for w in (False,True):
            self.assertAlmostEqual(float(self.loss(w).detach()),0,places=6)
        self.y.fill_(255)
        self.assertEqual(self.loss(True).item(),0)

    def test_uniform_and_weighted(self):
        m=self.y!=255
        reference=torch.nn.functional.kl_div(self.q.log_softmax(1),self.z.softmax(1),reduction='none').sum(1)[m].mean()
        torch.testing.assert_close(self.loss(False),reference)
        self.assertGreater(abs((self.loss(False)-self.loss(True)).item()),1e-6)
        # Constant teacher and constant exposure change imply equal weights.
        self.z=torch.zeros_like(self.z)
        self.x.fill_(.4)
        torch.testing.assert_close(self.loss(False),self.loss(True))

if __name__=='__main__':
    unittest.main()
