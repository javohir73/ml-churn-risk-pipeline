from src.generate_data import make_dataset
from src.train import train_model


def test_dataset_has_target_column():
    data = make_dataset(rows=50)
    assert "churned" in data.columns
    assert set(data["churned"].unique()).issubset({0, 1})


def test_model_can_predict():
    model = train_model()
    sample = make_dataset(rows=5).drop(columns=["churned"])
    predictions = model.predict(sample)
    assert len(predictions) == 5
