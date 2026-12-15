"""The production embedder keeps its model in a configured cache dir, not the system temp dir.

No model is downloaded: the fastembed constructor is replaced by a fake.
"""

from pathlib import Path

from ai_news.config import load_config
from ai_news.embedding import FastEmbedEmbedder


class FakeModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def embed(self, texts):
        return [FakeVector([float(len(t))]) for t in texts]


class FakeVector(list):
    def tolist(self):
        return list(self)


def test_the_model_is_loaded_from_the_cache_dir_on_first_embed_only(tmp_path):
    made: list[FakeModel] = []

    def factory(**kwargs):
        made.append(FakeModel(**kwargs))
        return made[-1]

    embedder = FastEmbedEmbedder(cache_dir=tmp_path / "models", model_factory=factory)
    assert made == []  # building one is cheap

    assert embedder.embed(["ab", "abc"]) == [[2.0], [3.0]]
    embedder.embed(["x"])

    [model] = made
    assert model.kwargs == {"model_name": "BAAI/bge-small-en-v1.5", "cache_dir": str(tmp_path / "models")}


def test_the_model_cache_defaults_to_next_to_the_database(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[paths]\ndatabase = "state/x.db"\n', encoding="utf-8")

    assert load_config(path, env_file=None).model_cache == tmp_path / "state" / "models"


def test_the_model_cache_can_be_configured(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[paths]\nmodel_cache = "cache/fastembed"\n', encoding="utf-8")

    assert load_config(path, env_file=None).model_cache == tmp_path / "cache" / "fastembed"


def test_shipped_config_keeps_the_model_beside_the_database():
    config = load_config(Path(__file__).parent.parent / "config.toml", env_file=None)

    assert config.model_cache == config.database.parent / "models"
