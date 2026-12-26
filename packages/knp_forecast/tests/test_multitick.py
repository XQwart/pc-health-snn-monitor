import unittest
import numpy as np
import altai_hardware as ah
from evaluate_multitick import make_spec, present, spike_counts, metrics, calibrate


class MultiTickTest(unittest.TestCase):
    def test_charge_and_reset(self):
        w = np.array([[4, -2], [3, 6]], dtype=np.int32)
        th = np.array([10, 9], dtype=np.int32)
        mem = np.array([[1, 0], [0, 1], [0, 0], [1, 0]], dtype=np.uint8)
        for ticks in [1, 5, 10, 15]:
            graph = make_spec(w, th, ticks)
            x = present(mem, graph.n_inputs, ticks)
            out, _ = ah.simulate_altai_network(graph,x)
            frames = out.reshape(len(mem),-1,2)
            if ticks>1:
                self.assertFalse(frames[:, -1].any())
            np.testing.assert_array_equal(frames[0],frames[-1])
            np.testing.assert_array_equal(frames.sum(axis=1),spike_counts(mem@w,th,ticks))
            if ticks == 10:
                self.assertEqual(int(frames[0,:,0].sum()),3)

    def test_vote_counts_not_boolean(self):
        counts = np.zeros((2,50),dtype=np.int32)
        counts[1,:3]=1
        counts[1,40]=4
        m = metrics(counts,np.array([0,4]))
        self.assertEqual(m['class_accuracy'],1)
        self.assertEqual(m['silence'],0.5)
        self.assertEqual(m['4']['tp'],1)

    def test_thresholds_grouped(self):
        mem=np.eye(5,dtype=np.uint8)
        weights=np.repeat(np.eye(5,dtype=np.int32)*4,10,axis=1)
        labels=np.arange(5)
        thresholds=calibrate(mem,weights,labels,5)
        self.assertTrue((thresholds>0).all())
        self.assertTrue((np.ptp(thresholds.reshape(5,10),axis=1)==0).all())
        self.assertEqual(metrics(spike_counts(mem@weights,thresholds,5),labels)['class_accuracy'],1)
