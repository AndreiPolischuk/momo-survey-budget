import unittest
import numpy as np
from cg import simplex_cg
from problem import generate, BUDGET, GOAL, PENALTY, gradient


class CGTest(unittest.TestCase):
    def test_reference(self):
        p, R = generate()
        A = BUDGET*R/GOAL
        x, trace = simplex_cg(A,p)
        self.assertEqual(len(trace)-1,34)
        self.assertGreater(trace[-2][1],1e-7)
        self.assertLessEqual(trace[-1][1],1e-7)
        self.assertTrue(np.all(np.diff([t[2] for t in trace]) <= 1e-15))
        self.assertAlmostEqual(x.sum(),1.)
        self.assertTrue(np.all(x>=0))
        # Независимая проверка системы ККТ на найденной грани.
        active = x>0
        self.assertEqual(active.sum(),77)
        B = A[:,active]
        H = B.T@B + PENALTY*np.eye(B.shape[1])
        ones = np.ones((B.shape[1],1))
        M = np.block([[H,ones],[ones.T,np.zeros((1,1))]])
        ref = np.linalg.solve(M,np.r_[B.T@p+PENALTY/len(x),1.])
        y = np.zeros_like(x)
        y[active] = ref[:-1]
        self.assertTrue(np.all(y[active]>0))
        self.assertTrue(np.all(gradient(A,p,y)[~active]+ref[-1]>=-1e-12))
        self.assertLess(np.linalg.norm(x-y),1e-6)
