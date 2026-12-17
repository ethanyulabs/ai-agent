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
    assert {name: model.fallback_model for name, model in registry.models.items()} == {
        "opus": "sonnet", "sonnet": None, "sol": "luna", "luna": None,
    }
