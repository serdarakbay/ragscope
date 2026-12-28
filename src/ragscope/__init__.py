"""ragscope: a RAG system that measures itself."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("ragscope")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
