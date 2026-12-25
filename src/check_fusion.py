"""Check equivalence, local intervention, gradient flow, and bounds."""
import unittest
import torch
from model import UNet
from fusion import Fusion


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.f = torch.rand(2,512,3,4)
        self.a = self.f*.1
        self.img = torch.zeros(2,3,96,128)

    def test_controls(self):
        self.assertTrue(torch.allclose(Fusion('A4')(self.f,self.a,self.img),
                                       (self.f+self.a)/2,atol=1e-6))
        m,n=Fusion('A5'),Fusion('A6')
        n.proposal.load_state_dict(m.proposal.state_dict())
        n.control='off'
        self.assertTrue(torch.equal(m(self.f,self.a,self.img),n(self.f,self.a,self.img)))
        self.assertTrue(torch.equal(m(self.f,self.a,self.img),m(self.f,self.a,self.img+2)))

    def test_bounds(self):
        m=Fusion('A6')
        m.capture=True
        self.img[0].fill_(-4)
        self.img[1].fill_(4)
        z=m(self.f,self.a,self.img)
        change=(z-self.f).abs().mean(1,True)/(self.f.abs().mean(1,True)+1e-6)
        self.assertTrue((change<=m.trace['budget']+1e-6).all())
        self.assertTrue((change[0]<change[1]).all())
        self.assertTrue(torch.equal(self.f,m(self.f,self.f,self.img)))
        zero=torch.zeros_like(self.f)
        self.assertTrue(torch.equal(zero,m(zero,zero,self.img)))
        mixed=torch.zeros_like(self.img)
        mixed[:,:,:,::2]=-5
        mixed[:,:,:,1::2]=5
        self.assertTrue((m.risk(mixed,(3,4))>m.risk(torch.zeros_like(mixed),(3,4))).all())

    def test_networks(self):
        torch.manual_seed(42)
        shared=UNet(True,pretrained=False).state_dict()
        x=torch.randn(2,3,96,128)
        proposal=None
        for g in ['A4','A5','A6']:
            torch.manual_seed(42)
            net=UNet(True,pretrained=False,fusion=g)
            weights=net.state_dict()
            self.assertTrue(all(torch.equal(v,weights[k]) for k,v in shared.items()))
            if g=='A5':
                proposal=net.fusion.proposal.state_dict()
            if g=='A6':
                self.assertTrue(all(torch.equal(v,net.fusion.proposal.state_dict()[k]) for k,v in proposal.items()))
            z=net(x)
            self.assertEqual(tuple(z.shape),(2,11,96,128))
            z.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            if g!='A4':
                self.assertGreater(sum(p.grad.abs().sum() for p in net.fusion.parameters()),0)
            print(g,sum(p.numel() for p in net.parameters()))


if __name__=='__main__':
    unittest.main()
