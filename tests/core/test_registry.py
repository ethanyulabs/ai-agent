import pytest

from agent_gateway.core.registry import ConfigError, load_registry


def test_registry_rejects_legacy_section(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text("""
[models.m-primary]
provider = "fake"
upstream_model = "primary"
input_usd_per_mtok = "4"
output_usd_per_mtok = "20"

[agents.assistant]
model = "m-primary"
""")
    with pytest.raises(ConfigError, match="agents"):
        load_registry(bad)


@pytest.mark.parametrize("fallback_model", ["ghost", "m-primary"], ids=["unregistered", "self-reference"])
def test_registry_rejects_invalid_fallback(tmp_path, fallback_model):
    manifest = tmp_path / "models.toml"
    manifest.write_text(f"""
default_model = "m-primary"
[models.m-primary]
provider = "fake"
upstream_model = "primary"
input_usd_per_mtok = "4"
output_usd_per_mtok = "20"
fallback_model = "{fallback_model}"
""")
    with pytest.raises(ConfigError, match=r"m-primary.*fallback_model"):
        load_registry(manifest)


def test_default_model_fallbacks():
    registry = load_registry("config/models.toml")
    assert registry.default_model == "opus"
    assert {name: model.fallback_model for name, model in registry.models.items()} == {
        "opus": "sonnet", "sonnet": None, "sol": "luna", "luna": None,
    }


@pytest.mark.parametrize(
    ("default_model", "error"),
    [("", "default_model"), ('default_model = "ghost"', "default_model.*ghost")],
    ids=["missing", "unregistered"],
)
def test_registry_rejects_invalid_default_model(tmp_path, default_model, error):
    manifest = tmp_path / "models.toml"
    manifest.write_text(f"""
{default_model}

[models.m-primary]
provider = "fake"
upstream_model = "primary"
input_usd_per_mtok = "4"
output_usd_per_mtok = "20"
""")
    with pytest.raises(ConfigError, match=error):
        load_registry(manifest)
