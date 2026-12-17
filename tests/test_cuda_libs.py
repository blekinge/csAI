"""Tests for the CUDA-runtime preload helper (csai.cuda_libs)."""

from csai import cuda_libs


def test_preload_returns_a_list_and_never_raises():
    # The contract is best-effort: with or without the GPU wheels installed,
    # preload() just returns the names of the libraries it loaded.
    assert isinstance(cuda_libs.preload(), list)


def test_lib_dirs_are_existing_directories():
    for path in cuda_libs._lib_dirs():
        assert path.is_dir()