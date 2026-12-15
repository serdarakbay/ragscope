"""Load Hugging Face models from the local cache first.

By default sentence-transformers asks the Hub whether each cached file is still current, which
costs several network round trips per model at every start. With `local_files_only=True` the
cached copy is used directly; only a model that is not cached yet is downloaded.
"""


def load_local_first(model_class, model_name: str, **kwargs):
    try:
        return model_class(model_name, local_files_only=True, **kwargs)
    except Exception:  # not cached yet (or incomplete): normal load, which raises real errors
        return model_class(model_name, **kwargs)
