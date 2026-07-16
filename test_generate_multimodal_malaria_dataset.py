import unittest

import numpy as np
import pandas as pd

from generate_multimodal_malaria_dataset import inject_outliers


class InjectOutliersTest(unittest.TestCase):
    def test_int_column_outlier_values_are_supported(self) -> None:
        df = pd.DataFrame({"Frequence_Respiratoire_par_min": [16, 18, 20]})
        rng = np.random.default_rng(0)

        out_df, summary = inject_outliers(
            df,
            rng,
            {"Frequence_Respiratoire_par_min": (1.0, 45.0, 60.0)},
        )

        self.assertEqual(summary["Frequence_Respiratoire_par_min"], 3)
        self.assertTrue(pd.api.types.is_integer_dtype(out_df["Frequence_Respiratoire_par_min"].dtype))


if __name__ == "__main__":
    unittest.main()
