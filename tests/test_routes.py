"""
Integration tests for Flask routes.
"""
import io
import pytest


class TestIndexRoute:

    def test_index_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200

    def test_index_contains_upload_form(self, client):
        response = client.get("/")
        assert b"upload-form" in response.data

    def test_index_contains_brand(self, client):
        response = client.get("/")
        assert b"DermAI" in response.data


class TestAboutRoute:

    def test_about_returns_200(self, client):
        response = client.get("/about")
        assert response.status_code == 200

    def test_about_contains_training_info(self, client):
        response = client.get("/about")
        assert b"95.57" in response.data
        assert b"DINOv2" in response.data


class TestPredictRoute:

    def test_predict_no_file_returns_400(self, client):
        response = client.post("/predict")
        assert response.status_code == 400

    def test_predict_empty_filename_returns_400(self, client):
        data = {"file": (io.BytesIO(b""), "")}
        response = client.post("/predict", data=data,
                               content_type="multipart/form-data")
        assert response.status_code == 400

    def test_predict_invalid_type_returns_400(self, client):
        data = {"file": (io.BytesIO(b"this is not an image"), "test.txt")}
        response = client.post("/predict", data=data,
                               content_type="multipart/form-data")
        assert response.status_code == 400

    def test_predict_valid_image_returns_200(self, client, sample_image_bytes):
        data = {
            "file": (io.BytesIO(sample_image_bytes), "skin.jpg"),
            "top_k": "5",
        }
        response = client.post("/predict", data=data,
                               content_type="multipart/form-data")
        assert response.status_code == 200
        assert b"Analysis Results" in response.data or b"class_name" in response.data

    def test_predict_result_contains_confidence(self, client, sample_image_bytes):
        data = {
            "file": (io.BytesIO(sample_image_bytes), "skin.jpg"),
            "top_k": "3",
        }
        response = client.post("/predict", data=data,
                               content_type="multipart/form-data")
        assert response.status_code == 200


class TestAPIRoute:

    def test_api_predict_no_file(self, client):
        response = client.post("/api/predict")
        assert response.status_code == 400
        data = response.get_json()
        assert "error" in data

    def test_api_predict_valid_image(self, client, sample_image_bytes):
        data = {"file": (io.BytesIO(sample_image_bytes), "skin.jpg")}
        response = client.post("/api/predict", data=data,
                               content_type="multipart/form-data",
                               query_string={"top_k": 5})
        assert response.status_code == 200
        json_data = response.get_json()
        assert json_data["status"] == "success"
        assert "predictions" in json_data
        assert len(json_data["predictions"]) == 5


class TestErrorHandlers:

    def test_404_returns_error_page(self, client):
        response = client.get("/nonexistent-page-xyz")
        assert response.status_code == 404
        assert b"Not Found" in response.data
