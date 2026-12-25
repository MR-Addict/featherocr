import unittest
from tools.reliability import calibrate, combine, fit
from tools.evaluate import paired


class ReliabilityTests(unittest.TestCase):
    def test_views(self):
        a = dict(path='x',split='dev',pred='AB',e=[1.])
        b = dict(a,pred='A8',e=[2.])
        self.assertEqual(combine(a,b,[1.]),dict(b,e=[2.,0.,1.,0.]))
        self.assertEqual(combine(b,b,[5.])['e'],[2.,1.,8.,8.])
        self.assertEqual(combine(a,dict(b,pred=''),[1.])['pred'],'AB')
        with self.assertRaises(ValueError):
            combine(a,dict(b,path='y'),[1.])
        with self.assertRaises(ValueError):
            combine(a,b,[1.,2.])

    def test_accounting(self):
        ref = dict(a='0',b='b',c='C',d='')
        raw = dict(a='0',b='b',c='c',d='x')
        report = paired(ref,raw,dict(raw,b=''))
        self.assertEqual(report['missed'],1)
        self.assertEqual(report['wrong'],1)
        self.assertEqual(report['correct_output'],1/3)
        self.assertEqual(report['false_positives'],1)
        with self.assertRaises(ValueError):
            paired(ref,raw,dict(raw,c='C'))

    def test_ties_and_false_accept_budget(self):
        row = dict(pred='A',text='A',score=.9,split='cal')
        rows = [row]*100+[dict(row,score=.7)]*20+[dict(row,score=.7,text='B')]*2
        self.assertEqual(calibrate(rows,.97,1),.9)
        self.assertEqual(calibrate(rows,.97,2),.7)
        self.assertEqual(calibrate(rows,.99,2),.9)

    def test_split_and_empty(self):
        for split in ['cal','blind','dev']:
            with self.assertRaises(ValueError):
                fit([dict(split=split)])
        with self.assertRaises(ValueError):
            fit([dict(split='fit',pred='')])
        for split in ['train','dev','blind']:
            with self.assertRaises(ValueError):
                calibrate([dict(split=split)],.97,5)
        with self.assertRaises(ValueError):
            calibrate([dict(split='cal',pred='')],.97,5)
