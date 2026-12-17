from pathlib import Path

import pytest

from agent_gateway.core.registry import ConfigError, load_registry


@pytest.mark.parametrize("invalid", [
    'model = "missing"',
    'model = "gpt-6.2-sol"\nfallback_model = "missing"',
    'model = "gpt-6.2-sol"\nfallback_model = "gpt-6.2-sol"',
    'model = "gpt-6.2-sol"\ntools = ["missing"]',
])
def test_r3_s5_registry_reference_validation(tmp_path, invalid):
    source = Path("config/agents.toml").read_text()
    assert load_registry("config/agents.toml").agents["gpt"].model == "gpt-6.2-sol"
    bad = tmp_path / "bad.toml"
    bad.write_text(f"{source}\n[agents.bad_agent]\n{invalid}\n")
    with pytest.raises(ConfigError, match="bad_agent") as error:
        load_registry(bad)
    if invalid == 'model = "missing"':
        assert "missing" in str(error.value)
