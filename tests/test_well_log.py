import unittest
from well_log_ml import (
    GaussianFaciesClassifier,
    LogSample,
    evaluate_interval,
    generate_synthetic_well,
    macro_f1,
)


class TestWellLogML(unittest.TestCase):
    def test_pay_sand_vs_shale_petrophysics(self):
        pay = evaluate_interval(LogSample(2010.0, gr_api=25.0, rhob_gcc=2.25, nphi_v=0.22, rt_ohmm=45.0, dt_usft=82.0))
        shale = evaluate_interval(LogSample(2020.0, gr_api=118.0, rhob_gcc=2.55, nphi_v=0.35, rt_ohmm=2.5, dt_usft=98.0))
        self.assertTrue(pay.is_net_pay)
        self.assertLess(pay.sw_archie, 0.35)
        self.assertFalse(shale.is_net_pay)
        self.assertGreater(shale.vsh_larionov, 0.7)

    def test_facies_classifier_macro_f1(self):
        data = generate_synthetic_well(n_intervals=360, seed=19)
        clf = GaussianFaciesClassifier().fit(data[:260])
        test = data[260:]
        score = macro_f1([y for _, y in test], [clf.predict(s) for s, _ in test])
        self.assertGreater(score, 0.90)


if __name__ == "__main__":
    unittest.main()
