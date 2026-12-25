"""Regression checks using the course guide's example and the actual split."""
import csv
import unittest
import numpy as np
import torch
from images import read
from pilot import confusion,metrics
from model import UNet


class Checks(unittest.TestCase):
    def test_ignore_and_absent(self):
        gt=np.array([0,0,1,255])
        pred=np.array([0,1,1,0])
        m=confusion(gt,pred,3)
        self.assertEqual(m.tolist(),[[1,1,0],[0,1,0],[0,0,0]])
        self.assertEqual(metrics(m)['iou'],[.5,.5,None])
        self.assertAlmostEqual(metrics(m)['accuracy'],2/3)

    def test_split(self):
        with open('splits/full.csv') as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len({r['image'] for r in rows}),701)
        self.assertEqual(len({r['mask'] for r in rows}),701)
        for s,n in [('train',367),('val',101),('test',233)]:
            part=[r for r in rows if r['split']==s]
            self.assertEqual(len(part),n)
            x,y=read(part[0])
            self.assertEqual(x.shape,(288,384,3))
            self.assertEqual(y.shape,(288,384))
            self.assertTrue(((y<=10)|(y==255)).all())
            self.assertTrue(np.all((x/255.)**2 <= x/255.))

    def test_shared_initialization(self):
        torch.manual_seed(42)
        a=UNet(False)
        torch.manual_seed(42)
        b=UNet(True)
        states=b.state_dict()
        for k,v in a.state_dict().items():
            self.assertTrue(torch.equal(v,states[k]),k)
        with torch.no_grad():
            x=torch.randn(1,3,96,128)
            self.assertEqual(a.eval()(x).shape,b.eval()(x).shape)
            self.assertEqual(a(x).shape,(1,11,96,128))


if __name__=='__main__':
    unittest.main()
