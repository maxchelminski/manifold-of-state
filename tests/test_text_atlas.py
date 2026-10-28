"""Synthetic geometry fixtures; no provider access or invented research data."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_text_atlas import build_text_atlas
from embedding_pilot import PREFIX, PROTOCOL_VERSION, request_identity


def fixture():
    docs, observations = [], {}
    for i, country in enumerate(["CHN", "IND", "RWA", "UKR"]):
        for channel in ["news", "official"]:
            identifier = country + channel
            text = "PRIVATE-TEXT-MARKER-" + identifier
            doc = {"id": identifier, "country": country, "channel": channel, "year": 2025,
                   "source_group": "PRIVATE-PUBLISHER-" + identifier, "text": text,
                   "content_hash": hashlib.sha256(text.encode()).hexdigest()}
            vector = [0.0] * 768
            vector[i] = 1.0
            docs.append(doc)
            observations[identifier] = {"vector": vector, "provenance": {k: doc[k] for k in
                ["country", "channel", "year", "source_group", "content_hash"]},
                "request_identity": request_identity(doc, "synthetic-model", 768)}
    return docs, {"dimensions": 768, "model": "synthetic-model", "channel_weights": None,
                  "prefix": PREFIX, "protocol_version": PROTOCOL_VERSION,
                  "observations": observations, "profiles": [{"vector": "IGNORE-STALE-PROFILE"}]}


class TextAtlasTests(unittest.TestCase):
    def test_same_vector_has_same_position_across_channels_and_full_space_distance(self):
        docs, result = fixture()
        atlas = build_text_atlas(docs, result)
        for news, official in zip(atlas["channels"]["news"]["observations"], atlas["channels"]["official"]["observations"]):
            self.assertEqual(news["country"], official["country"])
            np.testing.assert_allclose(news["positions"]["pca"], official["positions"]["pca"])
            self.assertTrue(all(abs(n["distance"] - 1) < 1e-10 for n in news["neighbors"]))
        all_coords = [o["positions"]["pca"] for c in atlas["channels"].values() for o in c["observations"]]
        self.assertAlmostEqual(atlas["global_scale_extent"], float(np.abs(all_coords).max()))

    def test_export_contains_geometry_counts_but_no_private_text_sources_or_vectors(self):
        docs, result = fixture()
        encoded = json.dumps(build_text_atlas(docs, result))
        for marker in ["PRIVATE-TEXT", "PRIVATE-PUBLISHER", "IGNORE-STALE", '"vector":', '"provenance":']:
            self.assertNotIn(marker, encoded)
        self.assertIn("768 learned coordinates", encoded)
        self.assertNotIn("3,072", encoded)

    def test_changed_content_attribution_or_model_cannot_reuse_old_embedding(self):
        docs, result = fixture()
        for field, value in [("country", "RWA"), ("content_hash", "changed"), ("source_group", "changed")]:
            broken = copy.deepcopy(docs)
            broken[0][field] = value
            with self.assertRaises(ValueError):
                build_text_atlas(broken, result)
        broken = copy.deepcopy(result)
        broken["model"] = "different-model"
        with self.assertRaises(ValueError):
            build_text_atlas(docs, broken)

    def test_missing_embeddings_do_not_turn_into_zero_coordinates(self):
        docs, result = fixture()
        del result["observations"]["CHNnews"]
        atlas = build_text_atlas(docs, result)
        self.assertEqual(atlas["meta"]["document_count"], 7)
        self.assertNotIn("CHN", [o["country"] for o in atlas["channels"]["news"]["observations"]])
        self.assertIn("CHN", [o["country"] for o in atlas["channels"]["official"]["observations"]])

    def test_country_without_any_accepted_vector_is_not_counted_as_plotted(self):
        docs, result = fixture()
        result["observations"]["RWAofficial"]["vector"][10] = 1.0
        del result["observations"]["CHNnews"]
        del result["observations"]["CHNofficial"]
        atlas = build_text_atlas(docs, result)
        self.assertEqual(atlas["meta"]["country_count"], 3)
        self.assertEqual(atlas["meta"]["selected_country_count"], 4)
        self.assertNotIn("CHN", [country["id"] for country in atlas["countries"]])

    def test_unassigned_multiple_years_and_rank_deficiency_fail_explicitly(self):
        docs, result = fixture()
        broken = copy.deepcopy(docs)
        broken[0]["country"] = "UNASSIGNED"
        with self.assertRaises(ValueError):
            build_text_atlas(broken, result)
        broken = copy.deepcopy(docs)
        broken[0]["year"] = 2024
        with self.assertRaises(ValueError):
            build_text_atlas(broken, result)
        for observation in result["observations"].values():
            observation["vector"] = result["observations"]["CHNnews"]["vector"]
        with self.assertRaises(ValueError):
            build_text_atlas(docs, result)
