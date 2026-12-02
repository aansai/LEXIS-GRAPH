def test_settings_load(test_settings):
    assert test_settings.environment == "test"
    assert test_settings.langsmith_tracing is False