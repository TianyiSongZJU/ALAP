"""Small analytic checks for reported quantities, independent of model checkpoints."""
import math
import unittest
import torch
from measure_gradient_gap import comparison
from measure_gradient_ablations import objectives


class GradientGapTests(unittest.TestCase):
    def test_denominator_and_absolute_norm(self):
        r = comparison([torch.tensor([3., 4.])], [torch.tensor([0., 4.])])
        self.assertEqual(r['gap_l2'], 3.)
        self.assertEqual(r['relative_gap'], .6)
        self.assertAlmostEqual(r['cosine'], .8)

    def test_theorem_score_identity(self):
        x = torch.tensor([.4, -.2], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([2., -1.], dtype=torch.float64)
        b = torch.tensor([-3., 4.], dtype=torch.float64)
        chosen, rejected = x@a, x@b
        gs, = torch.autograd.grad(-chosen, x, retain_graph=True)
        gd, = torch.autograd.grad(-torch.nn.functional.logsigmoid(.1*(chosen-rejected)), x)
        w = .1*torch.sigmoid(-.1*(chosen-rejected)).detach()
        torch.testing.assert_close(gd-gs, (1-w)*a+w*b)
        self.assertTrue(math.isclose(comparison([gs], [gd])['relative_gap'],
            float(torch.linalg.vector_norm(gd-gs)/torch.linalg.vector_norm(gs))))

    def test_zero_sft_denominator(self):
        with self.assertRaises(ValueError):
            comparison([torch.zeros(2)], [torch.ones(2)])

    def test_both_token_mean_gradient_and_reference(self):
        x = torch.tensor([.4, -.2], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([2., -1.], dtype=torch.float64)
        b = torch.tensor([-3., 4.], dtype=torch.float64)
        chosen, rejected = (x@a).reshape(1), (x@b).reshape(1)
        cr, rr = torch.tensor([1.3]), torch.tensor([-.9])
        losses = objectives(chosen,rejected,cr,rr,3,7,.1)
        margin = (chosen-cr)/3-(rejected-rr)/7
        weight = (.1*torch.sigmoid(-.1*margin)).detach()
        gradient, = torch.autograd.grad(losses['dpo_both_token_mean'],x)
        torch.testing.assert_close(gradient,-weight*(a/3-b/7))

    def test_unit_weight_removes_beta_and_sigmoid(self):
        x = torch.tensor([.4, -.2], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([2., -1.], dtype=torch.float64)
        b = torch.tensor([-3., 4.], dtype=torch.float64)
        chosen, rejected = (x@a).reshape(1), (x@b).reshape(1)
        for beta in [.1,1.]:
            losses = objectives(chosen,rejected,torch.zeros(1),torch.zeros(1),3,7,beta)
            gradient, = torch.autograd.grad(losses['dpo_unit_weight'],x,retain_graph=True)
            torch.testing.assert_close(gradient,-a+b)


if __name__ == '__main__':
    unittest.main()
