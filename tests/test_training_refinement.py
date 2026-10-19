"""CPU optimizer fixtures; none of these responses are CST evidence."""
import contextlib
import io
import unittest

import numpy as np
import torch

from mfsnn.data import make_loader
from mfsnn.models import MFSNN
from mfsnn.training import train_hf_branches, train_lfnn


class TrainingRefinementTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(13)
        self.x = np.linspace(-1., 1., 24, dtype=np.float32)[:, None]
        self.y = np.column_stack((.3*self.x[:, 0]+.1, -.2*self.x[:, 0]+.05)).astype(np.float32)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def loader(self, y=None):
        return make_loader(self.x, self.y if y is None else y, 24, False, 42)

    def fit(self, function, model, training, validation, options, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return function(model, training, validation, kwargs.get("lr", 1e-6), 0.,
                            kwargs.get("epochs", 2), kwargs.get("patience", 20), 1e-10,
                            torch.device("cpu"), options=options)

    def test_lbfgs_improves_known_linear_response(self):
        model = MFSNN(1, (), ())
        result = self.fit(train_lfnn, model, self.loader(), self.loader(),
                          {"lbfgs_max_iter": 25, "lbfgs_learning_rate": 1.})
        self.assertEqual(result.best_stage, "lbfgs")
        self.assertLess(result.best_validation_loss, 1e-6)
        self.assertIn("lbfgs", result.stages)
        self.assertEqual(len(result.stages), len(result.validation_loss))

    def test_hf_refinement_preserves_frozen_lf_and_learns_sum(self):
        model = MFSNN(1, (), ())
        before = {k: v.clone() for k, v in model.lfnn.state_dict().items()}
        result = self.fit(train_hf_branches, model, self.loader(), self.loader(),
                          {"lbfgs_max_iter": 25, "lbfgs_learning_rate": 1.})
        self.assertLess(result.best_validation_loss, 1e-6)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.lfnn.state_dict()[key]))
        self.assertFalse(any(p.requires_grad for p in model.lfnn.parameters()))
        with torch.no_grad():
            x = torch.from_numpy(self.x)
            stacked = torch.cat((x, model.forward_lf(x)), dim=1)
            self.assertTrue(torch.equal(model(x), model.hfnn1(stacked)+model.hfnn2(stacked)))

    def test_validation_worsening_refinement_restores_previous_best(self):
        model = MFSNN(1, (), ())
        with torch.no_grad():
            for p in model.lfnn.parameters():
                p.zero_()
        validation_y = np.zeros_like(self.y)
        training_y = np.ones_like(self.y)
        result = self.fit(train_lfnn, model, self.loader(training_y), self.loader(validation_y),
                          {"lbfgs_max_iter": 5, "lbfgs_learning_rate": 1.})
        with torch.no_grad():
            measured = float(model.forward_lf(torch.from_numpy(self.x)).square().mean())
        self.assertEqual(result.best_stage, "adam")
        self.assertAlmostEqual(measured, result.best_validation_loss, places=9)
        self.assertLess(measured, 1e-8)
        self.assertGreater(result.validation_loss[-1], measured)

    def test_scheduler_and_minimum_epochs_are_observable(self):
        model = MFSNN(1, (), ())
        with torch.no_grad():
            for p in model.lfnn.parameters():
                p.zero_()
        zeros = self.loader(np.zeros_like(self.y))
        result = self.fit(train_lfnn, model, zeros, zeros,
                          {"lr_scheduler_patience": 1, "lr_scheduler_factor": .5, "min_epochs": 4},
                          epochs=8, patience=2, lr=.01)
        self.assertGreaterEqual(len(result.train_loss), 4)
        self.assertLess(min(result.learning_rates), max(result.learning_rates))

    def test_nonfinite_training_stops_instead_of_saving_garbage(self):
        model = MFSNN(1, (), ())
        bad = self.y.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(FloatingPointError):
            self.fit(train_lfnn, model, self.loader(bad), self.loader(), {})


if __name__ == "__main__":
    unittest.main()
