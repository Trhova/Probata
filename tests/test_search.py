"""Hand-checked examples for the search stages, on fixtures small enough to verify.

Nothing here reads a full vector store. Each test builds a few rows or a small cohort on
disk and compares the pipeline against a value worked out by hand or against a naive
implementation of the same definition.
"""

import csv
import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import extract_embeddings  # noqa: E402

from probata.classifiers import group_balanced_weights
from probata.cohort import Cohort, size_matched_subset
from probata.embeddings import VectorStore
from probata.retrieval import cosine_matrix, pool_top, rank_of_targets
from probata.sequence_baselines import pool_bitscores, pool_evalues
from probata.whitening import background_statistics, unit_rows, whiten_rows


def write_csv(path, fieldnames, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestWhitening(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        mixing = rng.normal(size=(5, 5))
        self.background = (rng.normal(size=(400, 5)) @ mixing + 7.5).astype(np.float32)

    def test_background_is_decorrelated(self):
        mu, projection = background_statistics(self.background)
        np.testing.assert_allclose(mu, self.background.mean(axis=0), rtol=0, atol=2e-5)
        centred = (self.background - mu).astype(np.float64) @ projection.astype(np.float64)
        covariance = centred.T @ centred / len(centred)
        np.testing.assert_allclose(covariance, np.eye(5), atol=1e-6)

    def test_rows_are_unit_length(self):
        mu, projection = background_statistics(self.background)
        for rows in (unit_rows(self.background), whiten_rows(self.background, mu, projection)):
            np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-6)

    def test_blocking_does_not_change_the_estimate(self):
        whole = background_statistics(self.background, block=10_000)
        blocked = background_statistics(self.background, block=64)
        np.testing.assert_allclose(whole[0], blocked[0], atol=1e-5)
        np.testing.assert_allclose(whole[1], blocked[1], atol=1e-4)

    def test_shrinkage_shortens_the_scaling(self):
        _, plain = background_statistics(self.background)
        _, shrunk = background_statistics(self.background, shrinkage=1.0)
        self.assertLess(np.linalg.norm(shrunk, axis=0).max(),
                        np.linalg.norm(plain, axis=0).max())


class TestPooling(unittest.TestCase):
    def test_depth_one_is_the_best_match(self):
        matrix = np.array([[0.1, 0.9, 0.4], [0.5, 0.2, 0.8]])
        np.testing.assert_allclose(pool_top(matrix, 1), [0.5, 0.9, 0.8])

    def test_mean_of_the_best_matches(self):
        matrix = np.array([[0.1], [0.5], [0.9], [0.3]])
        self.assertAlmostEqual(float(pool_top(matrix, 2)[0]), 0.7)
        self.assertAlmostEqual(float(pool_top(matrix, 3)[0]), (0.3 + 0.5 + 0.9) / 3)

    def test_depth_is_clamped_to_the_references(self):
        matrix = np.array([[0.2], [0.6]])
        np.testing.assert_allclose(pool_top(matrix, 8), pool_top(matrix, 2))

    def test_matches_a_naive_pool(self):
        rng = np.random.default_rng(11)
        matrix = rng.normal(size=(9, 40))
        for k in range(1, 9):
            naive = np.array([np.sort(column)[-min(k, 9):].mean() for column in matrix.T])
            np.testing.assert_allclose(pool_top(matrix, k), naive, atol=1e-12)

    def test_cosine_matrix_orientation(self):
        rng = np.random.default_rng(5)
        references = unit_rows(rng.normal(size=(3, 6)).astype(np.float32))
        candidates = unit_rows(rng.normal(size=(7, 6)).astype(np.float32))
        matrix = cosine_matrix(references, candidates, block=2)
        self.assertEqual(matrix.shape, (3, 7))
        np.testing.assert_allclose(matrix, np.asarray(references, dtype=np.float64)
                                   @ np.asarray(candidates, dtype=np.float64).T, atol=1e-12)


class TestRanking(unittest.TestCase):
    def setUp(self):
        self.hashes = np.array(["aa", "bb", "cc", "dd"])

    def test_strictly_better_candidates_come_first(self):
        scores = np.array([0.9, 0.5, 0.7, 0.1])
        self.assertEqual(rank_of_targets(scores, self.hashes, [1]), [3])

    def test_ties_break_by_sequence_hash(self):
        scores = np.array([0.5, 0.5, 0.5, 0.1])
        self.assertEqual(rank_of_targets(scores, self.hashes, [0, 1, 2]), [1, 2, 3])

    def test_floor_and_nonfinite_scores_are_misses(self):
        scores = np.array([0.9, 0.0, -np.inf, 0.4])
        self.assertEqual(rank_of_targets(scores, self.hashes, [1, 2], floor=0.0), [0, 0])
        self.assertEqual(rank_of_targets(scores, self.hashes, [3], floor=0.0), [2])


class TestSequencePooling(unittest.TestCase):
    def test_unreported_bit_scores_are_absent_at_depth_one(self):
        matrix = np.array([[0.0, 40.0], [0.0, 10.0]])
        scores = pool_bitscores(matrix, 1)
        self.assertEqual(float(scores[1]), 40.0)
        self.assertFalse(np.isfinite(scores[0]))

    def test_deeper_pools_score_unreported_pairs_zero(self):
        matrix = np.array([[0.0, 40.0], [0.0, 10.0], [30.0, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(pool_bitscores(matrix, 4), [30 / 4, 50 / 4])

    def test_evalue_pool_always_divides_by_the_depth(self):
        matrix = np.array([[1e-10], [1e-20], [np.inf]])
        self.assertAlmostEqual(float(pool_evalues(matrix, 1e-180, depth=7)[0]), 30 / 7)

    def test_unreported_pairs_do_not_displace_reported_weak_hits(self):
        # -log10(5.0) is negative, yet it is a reported alignment and enters the pool.
        matrix = np.array([[5.0], [np.inf], [np.inf]])
        expected = -np.log10(5.0) / 2
        self.assertAlmostEqual(float(pool_evalues(matrix, 1e-180, depth=2)[0]), expected)

    def test_a_candidate_with_no_alignment_is_unranked(self):
        matrix = np.array([[np.inf], [np.inf]])
        self.assertFalse(np.isfinite(pool_evalues(matrix, 1e-180, depth=7)[0]))


class TestWeighting(unittest.TestCase):
    def test_classes_and_groups_share_the_mass(self):
        labels = [1, 1, 1, 0, 0]
        groups = ["g1", "g1", "g2", "u1", "u2"]
        w = group_balanced_weights(labels, groups)
        self.assertAlmostEqual(w.sum(), len(labels))
        positives, zeros = w[:3], w[3:]
        self.assertAlmostEqual(positives.sum(), zeros.sum())
        self.assertAlmostEqual(positives[0] + positives[1], positives[2])
        self.assertAlmostEqual(zeros[0], zeros[1])


class TestVectorStore(unittest.TestCase):
    """A three-protein store with one encoder."""

    def build(self, root):
        vectors = Path(root) / "vectors"
        vectors.mkdir()
        (vectors / "ids.tsv").write_text(
            "sequence_sha256\trole\naa\tbackground\nbb\tbank\ncc\ttarget\n")
        (vectors / "bank.tsv").write_text("sequence_sha256\tgroup_id\tsplit\nbb\tg1\ttrain\n")
        np.save(vectors / "E.npy", np.arange(6, dtype=np.float32).reshape(3, 2))
        return vectors

    def test_roles_rows_and_axis(self):
        with tempfile.TemporaryDirectory() as root:
            store = VectorStore(self.build(root))
            self.assertEqual((store.background, store.targets), (["aa"], ["cc"]))
            self.assertEqual(store.encoders, ["E"])
            np.testing.assert_array_equal(store.rows("E", ["cc", "aa"]),
                                          [[4.0, 5.0], [0.0, 1.0]])
            self.assertEqual(store.bank("E")["train_ids"], ["bb"])
            self.assertEqual(store.axis_sha256,
                             hashlib.sha256(b"aa\nbb\ncc").hexdigest())

    def test_bank_table_may_sit_outside_the_store(self):
        with tempfile.TemporaryDirectory() as root:
            vectors = self.build(root)
            moved = Path(root) / "bank.tsv"
            (vectors / "bank.tsv").rename(moved)
            self.assertEqual(VectorStore(vectors, bank=moved).bank("E")["train_ids"], ["bb"])
            with self.assertRaises(ValueError):
                VectorStore(vectors).bank("E")

    def test_a_store_without_bank_rows_serves_the_other_stages(self):
        with tempfile.TemporaryDirectory() as root:
            vectors = self.build(root)
            (vectors / "ids.tsv").write_text(
                "sequence_sha256\trole\naa\tbackground\ncc\ttarget\n")
            np.save(vectors / "E.npy", np.arange(4, dtype=np.float32).reshape(2, 2))
            store = VectorStore(vectors)
            self.assertEqual(store.bank_ids, [])
            np.testing.assert_array_equal(store.rows("E", ["cc"]), [[2.0, 3.0]])

    def test_changed_row_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            vectors = self.build(root)
            np.save(vectors / "E.npy", np.zeros((4, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                VectorStore(vectors).matrix("E")

    def test_rows_must_be_in_hash_order(self):
        with tempfile.TemporaryDirectory() as root:
            vectors = self.build(root)
            (vectors / "ids.tsv").write_text(
                "sequence_sha256\trole\ncc\ttarget\nbb\tbank\naa\tbackground\n")
            with self.assertRaises(ValueError):
                VectorStore(vectors)


class TestAxisFile(unittest.TestCase):
    """``scripts/extract_embeddings.py`` writes one row axis for every encoder."""

    def test_axis_is_written_once_and_confirmed_after(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ids.tsv"
            roles = {"aa": "background", "bb": "target"}
            text = extract_embeddings.write_axis(path, ["aa", "bb"], roles)
            self.assertEqual(text, "sequence_sha256\trole\naa\tbackground\nbb\ttarget\n")
            extract_embeddings.write_axis(path, ["aa", "bb"], roles)
            with self.assertRaises(ValueError):
                extract_embeddings.write_axis(path, ["aa"], roles)


class TestCohort(unittest.TestCase):
    """A four-entry, two-fold cohort with one dependency group of two entries."""

    entries = [
        dict(product_id="a1", sequence_sha256="h1", group_id="g1", endpoint="x", fold=0),
        dict(product_id="a2", sequence_sha256="h2", group_id="g1", endpoint="x", fold=0),
        dict(product_id="b1", sequence_sha256="h3", group_id="g2", endpoint="x", fold=1),
        dict(product_id="b2", sequence_sha256="h4", group_id="g3", endpoint="x", fold=1),
    ]
    searches = [
        dict(search_id="x_fold0", endpoint="x", held_out_fold=0,
             targets=["a1", "a2"], references=["b1", "b2"]),
        dict(search_id="x_fold1", endpoint="x", held_out_fold=1,
             targets=["b1", "b2"], references=["a1", "a2"]),
    ]
    identity = [
        dict(target="a1", reference="b1", ceiling="id30"),
        dict(target="a2", reference="b1", ceiling="id30"),
        dict(target="a2", reference="b2", ceiling="id30"),
        dict(target="b1", reference="a1", ceiling="id30"),
    ]

    def build(self, directory, searches=None):
        directory = Path(directory)
        write_csv(directory / "cohort.csv",
                  ["product_id", "sequence_sha256", "group_id", "endpoint", "fold"],
                  self.entries)
        write_csv(directory / "reference_identity.csv.gz",
                  ["target", "reference", "ceiling"], self.identity)
        (directory / "searches.json").write_text(json.dumps(searches or self.searches))
        return Cohort(directory)

    def test_searches_hold_out_whole_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort = self.build(directory)
            self.assertEqual(cohort.summary(), dict(entries=4, groups=3, searches=2,
                                                    endpoint_counts={"x": 2 + 2}))
            first = cohort.searches[0]
            self.assertEqual(first.target_hashes, ("h1", "h2"))
            self.assertEqual(first.reference_hashes, ("h3", "h4"))

    def test_a_group_spanning_both_sides_is_rejected(self):
        leaking = [dict(self.searches[0], targets=["a1"], references=["a2", "b1"])]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.build(directory, leaking)

    def test_restricted_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort = self.build(directory)
            search = cohort.searches[0]
            self.assertEqual(cohort.restricted_references(search, "none"),
                             {"a1": ["b1", "b2"], "a2": ["b1", "b2"]})
            self.assertEqual(cohort.restricted_references(search, "id30"),
                             {"a1": ["b1"], "a2": ["b1", "b2"]})
            matched = cohort.restricted_references(search, "random30")
            self.assertEqual({p: len(v) for p, v in matched.items()}, {"a1": 1, "a2": 2})
            self.assertTrue(all(set(v) <= set(search.references) for v in matched.values()))
            with self.assertRaises(ValueError):
                cohort.restricted_references(search, "id25")

    def test_the_size_matched_draw_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            cohort = self.build(directory)
            search = cohort.searches[0]
            again = [size_matched_subset(search, "a1", cohort.hash_of, 1, "id30")
                     for _ in range(3)]
            self.assertEqual(len(set(map(tuple, again))), 1)
            self.assertNotEqual(size_matched_subset(search, "a1", cohort.hash_of, 1, "id30"),
                                size_matched_subset(search, "a1", cohort.hash_of, 2, "id30"))
            with self.assertRaises(ValueError):
                size_matched_subset(search, "a1", cohort.hash_of, 3, "id30")


if __name__ == "__main__":
    unittest.main()
