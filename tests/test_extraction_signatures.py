from pathlib import Path

from arabic_t2v.extraction import _sha256_strings, _video_stat_signature


def test_text_signature_is_order_sensitive_and_content_sensitive():
    assert _sha256_strings(["col", "v1", "text one"]) != _sha256_strings(
        ["col", "v1", "text two"]
    )
    assert _sha256_strings(["col", "v1", "v2"]) != _sha256_strings(
        ["col", "v2", "v1"]
    )
    # Length-prefixing avoids ambiguous concatenations.
    assert _sha256_strings(["ab", "c"]) != _sha256_strings(["a", "bc"])


def test_video_stat_signature_changes_when_file_changes(tmp_path: Path):
    first = tmp_path / "v1.mp4"
    second = tmp_path / "v2.mp4"
    first.write_bytes(b"video-one")
    second.write_bytes(b"video-two")

    before = _video_stat_signature([first, second])
    first.write_bytes(b"video-one-updated-with-different-size")
    after = _video_stat_signature([first, second])

    assert before != after
