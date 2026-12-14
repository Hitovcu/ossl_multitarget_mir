"""Six-test leakage, invariance, and mathematical verification suite for Paper G."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paper_g import (
    COHORT_SPECS,
    MIR_BANDS,
    NIR_BANDS,
    PROJECT_ROOT,
    SRC_NIR_COLS,
    TGT_NIR_COLS,
    Y_COLS,
    file_sha256,
)
from paper_g.prepare_cohorts import build_paper_g_cohorts
from paper_g.run_paper_g import run_all_fits
from paper_g.score_paper_g import score_all
from paper_g.views_and_chemometrics import fit_dipls_single


def _make_synthetic_ossl_fixture(root: Path) -> Path:
    """Create a realistic multi-cohort synthetic OSSL v1.3 directory for fast, exact invariance tests."""
    rng = np.random.RandomState(42)
    data_dir = root / "Neospectra"
    data_dir.mkdir(parents=True, exist_ok=True)

    nir_rows = []
    site_rows = []
    lab_rows = []
    mir_rows = []

    cohort_defs = [
        ("KSSL", "y", "22030075", "22030076", 160, "United States"),
        ("KSSL", "y", "22030075", "22030076", 12, "Kenya"),
        ("KSSL", "n", "21020075", "21020076", 160, "United States"),
        ("Woodwell", "n", "21020033", "21020072", 160, "United States"),
    ]

    smp_counter = 10000
    for c_idx, (lab_name, acc, s_src, s_tgt, n_blocks, country) in enumerate(cohort_defs):
        for b in range(n_blocks):
            smp_counter += 1
            smp_id = f"SMP_{smp_counter}"
            lay_id = "L1"
            lat = f"{30.0 + c_idx * 5.0 + b * 0.01:.6f}"
            lon = f"{-95.0 - c_idx * 5.0 - b * 0.01:.6f}"

            latent = rng.randn(4)
            clay = float(np.clip(25.0 + 8.0 * latent[0], 2.0, 60.0))
            silt = float(np.clip(35.0 + 8.0 * latent[1], 5.0, 65.0))
            sand = float(np.clip(100.0 - clay - silt + rng.normal(0.0, 0.2), 1.0, 90.0))
            oc = float(np.clip(2.5 + 1.1 * latent[2], 0.1, 9.0))
            ntot = float(np.clip(0.18 + 0.07 * latent[2] + 0.01 * rng.randn(), 0.01, 0.9))
            ph = float(np.clip(6.2 + 0.6 * latent[3], 4.2, 8.5))
            cec = float(np.clip(15.0 + 4.0 * latent[0] + 2.5 * latent[2], 1.5, 45.0))

            w_grid = np.linspace(-1.0, 1.0, len(NIR_BANDS))
            base_nir = (
                0.32
                - 0.03 * oc
                + 0.04 * latent[0] * np.sin(3.0 * w_grid)
                + 0.03 * latent[1] * np.cos(5.0 * w_grid)
                + 0.05 * latent[2] * np.exp(-8.0 * (w_grid - 0.3) ** 2)
                + 0.02 * latent[3] * w_grid
            )
            src_spec = base_nir + rng.normal(0.0, 0.003, size=len(NIR_BANDS))
            tgt_spec = base_nir + 0.015 + 0.008 * w_grid + rng.normal(0.0, 0.003, size=len(NIR_BANDS))

            mir_grid = np.linspace(-1.0, 1.0, len(MIR_BANDS))
            mir_spec = (
                0.8
                + 0.20 * latent[0] * np.sin(6.0 * mir_grid)
                + 0.20 * latent[2] * np.cos(8.0 * mir_grid)
                + 0.15 * latent[3] * mir_grid
                + rng.normal(0.0, 0.01, size=len(MIR_BANDS))
            )

            prop_dict = {
                "oc_usda.c729_w.pct": oc,
                "n.tot_usda.a623_w.pct": ntot,
                "clay.tot_usda.a334_w.pct": clay,
                "silt.tot_usda.c62_w.pct": silt,
                "sand.tot_usda.c60_w.pct": sand,
                "ph.h2o_usda.a268_index": ph,
                "cec_usda.a723_cmolc.kg": cec,
            }

            # Layer average row + two Instrument average rows
            avg_key = f"AVG::{smp_counter}"
            records = [
                (avg_key, "Layer average", "", "", "", 0.5 * (src_spec + tgt_spec)),
                (f"INST::{smp_counter}::{s_src}", "Instrument average", lab_name, s_src, acc, src_spec),
                (f"INST::{smp_counter}::{s_tgt}", "Instrument average", lab_name, s_tgt, acc, tgt_spec),
            ]
            for rkey, pres, rlab, rser, racc, spec_vec in records:
                nir_row = {
                    "id.layer_local_c": rkey,
                    "scan.lab_src_txt": rlab,
                    "scan.scanner.name_src_txt": "NeoSpectra",
                    "scan.scanner.sn_src_int": rser,
                    "scan.accessory_src_txt": racc,
                }
                for col, val in zip(NIR_BANDS, spec_vec):
                    nir_row[col] = float(val)
                nir_rows.append(nir_row)

                site_rows.append(
                    {
                        "id.layer_local_c": rkey,
                        "id.kssl.smp_local_txt": smp_id,
                        "id.kssl.lay_local_txt": lay_id,
                        "id.presentation_src_txt": pres,
                        "loc.country_src_txt": country,
                        "latitude.point_wgs84_dd": lat if country == "United States" else np.nan,
                        "longitude.point_wgs84_dd": lon if country == "United States" else np.nan,
                    }
                )
                lab_rows.append({"id.layer_local_c": rkey, **prop_dict})

            if country == "United States" and (b % 15 != 0):
                mir_row = {"id.layer_local_c": avg_key}
                for col, val in zip(MIR_BANDS, mir_spec):
                    mir_row[col] = float(val)
                mir_rows.append(mir_row)

    pd.DataFrame(nir_rows).to_csv(data_dir / "ossl_nir_v1.3.csv.gz", index=False, compression="gzip")
    pd.DataFrame(mir_rows).to_csv(data_dir / "ossl_mir_v1.3.csv.gz", index=False, compression="gzip")
    pd.DataFrame(site_rows).to_csv(data_dir / "ossl_soilsite_v1.3.csv.gz", index=False, compression="gzip")
    pd.DataFrame(lab_rows).to_csv(data_dir / "ossl_soillab_v1.3.csv.gz", index=False, compression="gzip")
    return data_dir


class TestPaperGSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="paper_g_test_"))
        cls.data_dir = _make_synthetic_ossl_fixture(cls.tmpdir)
        cls.cohort_dir = cls.tmpdir / "cohorts"
        cls.build_info = build_paper_g_cohorts(cls.data_dir, cls.cohort_dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_01_cross_cohort_and_intra_seed_disjointness(self):
        all_cohort_soils = []
        for cid in COHORT_SPECS:
            s_dir = self.cohort_dir / cid / "seed_17"
            b = pd.read_csv(s_dir / "B.csv")
            p = pd.read_csv(s_dir / "P.csv")
            l = pd.read_csv(s_dir / "L.csv")
            t = pd.read_csv(s_dir / "T.csv")
            sets_s = [set(df["soil_id"]) for df in (b, p, l, t)]
            sets_blk = [set(df["block_id"]) for df in (b, p, l, t)]
            for i in range(4):
                for j in range(i + 1, 4):
                    self.assertEqual(len(sets_s[i] & sets_s[j]), 0)
                    self.assertEqual(len(sets_blk[i] & sets_blk[j]), 0)
            all_cohort_soils.append(set().union(*sets_s))
        self.assertEqual(len(all_cohort_soils[0] & all_cohort_soils[1]), 0)
        self.assertEqual(len(all_cohort_soils[0] & all_cohort_soils[2]), 0)
        self.assertEqual(len(all_cohort_soils[1] & all_cohort_soils[2]), 0)

    def test_02_mir_schema_absent_outside_B_mir(self):
        s_dir = self.cohort_dir / "C1_KSSL_y" / "seed_17"
        for fn in ("B.csv", "P.csv", "L.csv", "T.csv"):
            cols = list(pd.read_csv(s_dir / fn, nrows=2).columns)
            self.assertFalse(any(c.startswith("scan_mir.") for c in cols), f"MIR leaked into {fn}")
        p_cols = list(pd.read_csv(s_dir / "P.csv", nrows=2).columns)
        self.assertFalse(any(c in Y_COLS for c in p_cols), "Targets leaked into P.csv")
        nonus_cols = list(pd.read_csv(self.cohort_dir / "C1_KSSL_y" / "NonUS_T.csv", nrows=2).columns)
        self.assertFalse(any(c.startswith("scan_mir.") for c in nonus_cols))

    def test_03_t_canary_mutation_byte_identical_checkpoints(self):
        c_orig = self.tmpdir / "cohorts_t_orig"
        c_mut = self.tmpdir / "cohorts_t_mut"
        shutil.copytree(self.cohort_dir, c_orig)
        shutil.copytree(self.cohort_dir, c_mut)

        # Corrupt T.csv and NonUS_T.csv spectra and labels by +999.0
        for p in [c_mut / "C1_KSSL_y" / "seed_17" / "T.csv", c_mut / "C1_KSSL_y" / "NonUS_T.csv"]:
            df = pd.read_csv(p)
            for col in Y_COLS + SRC_NIR_COLS[:5] + TGT_NIR_COLS[:5]:
                df[col] = df[col] + 999.0
            df.to_csv(p, index=False)

        fit_a = self.tmpdir / "fit_a"
        fit_b = self.tmpdir / "fit_b"
        run_all_fits(c_orig, fit_a, cohorts=("C1_KSSL_y",), seeds=(17,), epochs_main=6, epochs_adapt=4, verify_manifest=False)
        run_all_fits(c_mut, fit_b, cohorts=("C1_KSSL_y",), seeds=(17,), epochs_main=6, epochs_adapt=4, verify_manifest=False)

        sha_a = file_sha256(fit_a / "C1_KSSL_y/seed_17/fitted_models.pkl")
        sha_b = file_sha256(fit_b / "C1_KSSL_y/seed_17/fitted_models.pkl")
        self.assertEqual(sha_a, sha_b, "Checkpoint changed when T.csv / NonUS_T.csv were mutated!")

    def test_04_non_b_mir_canary_invariance(self):
        data_mut = self.tmpdir / "Neospectra_mir_mut"
        shutil.copytree(self.data_dir, data_mut)
        b_soils = set(pd.read_csv(self.cohort_dir / "C1_KSSL_y/seed_17/B.csv")["soil_id"])
        site = pd.read_csv(data_mut / "ossl_soilsite_v1.3.csv.gz", dtype=str)
        site["soil_id"] = site["id.kssl.smp_local_txt"] + "|" + site["id.kssl.lay_local_txt"]
        key_to_soil = dict(zip(site["id.layer_local_c"], site["soil_id"]))

        mir = pd.read_csv(data_mut / "ossl_mir_v1.3.csv.gz")
        non_b_mask = ~mir["id.layer_local_c"].map(key_to_soil).isin(b_soils)
        self.assertTrue(non_b_mask.sum() > 10)
        mir.loc[non_b_mask, MIR_BANDS[:20]] += 555.0
        mir.to_csv(data_mut / "ossl_mir_v1.3.csv.gz", index=False, compression="gzip")

        c_mut2 = self.tmpdir / "cohorts_mir_mut"
        build_paper_g_cohorts(data_mut, c_mut2)
        self.assertEqual(
            file_sha256(self.cohort_dir / "C1_KSSL_y/seed_17/B_mir.csv"),
            file_sha256(c_mut2 / "C1_KSSL_y/seed_17/B_mir.csv"),
            "B_mir.csv changed when non-B MIR rows were mutated!",
        )

    def test_05_dipls_reduces_to_pls1_and_monotonically_reduces_discrepancy(self):
        rng = np.random.RandomState(7)
        Xs = rng.randn(80, 40)
        ys = 2.0 * Xs[:, 0] - 1.5 * Xs[:, 1] + 0.2 * rng.randn(80)
        Xu = rng.randn(30, 40)
        Xu[:, 0] += 3.5  # strong shift on feature 0

        pls = PLSRegression(n_components=5, scale=False).fit(Xs, ys)
        c_pls = pls.coef_.ravel()
        b_pls = float(pls._y_mean.ravel()[0] - np.dot(pls._x_mean.ravel(), c_pls))

        c_0, b_0, disc_0 = fit_dipls_single(Xs, ys, Xu, n_components=5, gamma=0.0)
        np.testing.assert_allclose(Xs @ c_0 + b_0, Xs @ c_pls + b_pls, atol=1e-9)

        _, _, disc_10 = fit_dipls_single(Xs, ys, Xu, n_components=5, gamma=10.0)
        _, _, disc_500 = fit_dipls_single(Xs, ys, Xu, n_components=5, gamma=500.0)
        self.assertLess(disc_10, disc_0)
        self.assertLess(disc_500, disc_10)

    def test_06_end_to_end_lock_and_scorer_tamper_refusal(self):
        fit_ok = self.tmpdir / "fit_ok"
        score_ok = self.tmpdir / "score_ok"
        run_all_fits(self.cohort_dir, fit_ok, cohorts=("C1_KSSL_y",), seeds=(17,), epochs_main=5, epochs_adapt=3)
        res = score_all(self.cohort_dir, fit_ok, score_ok, n_boot=100)
        self.assertGreater(res["n_property_metric_rows"], 100)

        # Tamper with checkpoint bytes -> scorer must refuse
        ckpt_p = fit_ok / "C1_KSSL_y/seed_17/fitted_models.pkl"
        orig_bytes = ckpt_p.read_bytes()
        ckpt_p.write_bytes(orig_bytes + b"tamper")
        with self.assertRaises(RuntimeError):
            score_all(self.cohort_dir, fit_ok, self.tmpdir / "score_fail", n_boot=50)
        ckpt_p.write_bytes(orig_bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
