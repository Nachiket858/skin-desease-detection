"""
Unit tests for the prediction pipeline.
"""
import pytest
from model.class_names import CLASS_NAMES, NUM_CLASSES
from model.predictor import predict


class TestPredictor:

    def test_returns_list(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=5)
        assert isinstance(results, list), "predict() must return a list"

    def test_top_k_count(self, sample_pil_image):
        for k in [1, 3, 5]:
            results = predict(sample_pil_image, top_k=k)
            assert len(results) == k, f"Expected {k} results, got {len(results)}"

    def test_result_structure(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=3)
        required_keys = {"rank", "class_name", "confidence", "category", "severity", "description"}
        for r in results:
            assert required_keys.issubset(r.keys()), f"Missing keys in result: {r.keys()}"

    def test_class_names_are_valid(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=5)
        for r in results:
            assert r["class_name"] in CLASS_NAMES, f"Unknown class: {r['class_name']}"

    def test_confidence_range(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=5)
        for r in results:
            assert 0.0 <= r["confidence"] <= 100.0, (
                f"Confidence out of range: {r['confidence']}"
            )

    def test_confidence_sum_plausible(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=NUM_CLASSES)
        total = sum(r["confidence"] for r in results)
        assert 99.0 <= total <= 101.0, f"Softmax probabilities should sum to ~100, got {total}"

    def test_ranked_descending(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=5)
        confidences = [r["confidence"] for r in results]
        assert confidences == sorted(confidences, reverse=True), (
            "Results must be sorted by descending confidence"
        )

    def test_top_rank_is_one(self, sample_pil_image):
        results = predict(sample_pil_image, top_k=3)
        assert results[0]["rank"] == 1

    def test_rgb_conversion(self):
        """RGBA images should still work (converted internally)."""
        from PIL import Image
        rgba_img = Image.new("RGBA", (224, 224), (200, 140, 120, 180))
        results = predict(rgba_img, top_k=3)
        assert len(results) == 3
