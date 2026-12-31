# tests/conftest.py
def pytest_ignore_collect(collection_path, config):
    """Don't import live modules during an offline run.

    Importing a live module can construct providers or hit the network,
    which must never happen in the offline suite.
    """
    markexpr = config.getoption("markexpr") or ""
    if collection_path.name.endswith("_live.py") and "not live" in markexpr:
        return True
    return None