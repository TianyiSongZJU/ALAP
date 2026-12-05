"""Analytic quadratic verifies full trajectory Jacobian and FO disconnection."""
import unittest
import torch
from experiment import unroll, gradient


class GradientTest(unittest.TestCase):
    def test_quadratic(self):
        torch.manual_seed(3)
        for k in [2,4,8]:
            initial = (torch.tensor([0.4,-0.7],dtype=torch.float64,requires_grad=True),)
            h = torch.tensor([[1.3,0.2],[0.2,2.1]],dtype=torch.float64)
            target = torch.tensor([0.6,-0.3],dtype=torch.float64)
            def loss(params, safe):
                x, = params
                return (x @ h @ x / 2) if safe else (x-target).square().sum()/2
            lr = 0.1
            fo, end, _ = gradient(loss,initial,[True]*k,False,lr,False)
            exact, end2, _ = gradient(loss,initial,[True]*k,False,lr,True)
            a = torch.linalg.matrix_power(torch.eye(2,dtype=torch.float64)-lr*h,k)
            torch.testing.assert_close(end[0],a@initial[0])
            torch.testing.assert_close(end[0],end2[0],rtol=0,atol=0)
            torch.testing.assert_close(fo[0],end[0]-target)
            torch.testing.assert_close(exact[0],a.T@(end[0]-target))
            detached = unroll(loss,initial,[True]*k,lr,False)
            self.assertIsNone(torch.autograd.grad(loss(detached,False),initial,allow_unused=True)[0])
            for i in range(2):
                values=[]
                for sign in [-1,1]:
                    x=initial[0].detach().clone()
                    x[i]+=sign*1e-5
                    values.append(loss(unroll(loss,(x.requires_grad_(),),[True]*k,lr,False),False))
                torch.testing.assert_close((values[1]-values[0])/2e-5,exact[0][i])

if __name__ == '__main__':
    unittest.main()
