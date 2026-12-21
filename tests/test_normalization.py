from arabic_t2v.normalization import (
    normalize_baseline_text,
    remove_selected_prefix_hyphens,
)


def test_baseline_normalization_preserves_apostrophes_and_lowercases():
    assert normalize_baseline_text("Pier 39, T-shirt!") == "pier 39 t shirt"
    assert normalize_baseline_text("te9'reb") == "te9'reb"


def test_baseline_normalization_removes_arabic_diacritics_but_preserves_latin_marks():
    assert normalize_baseline_text("كَامِيرَا el-kamera") == "كاميرا el kamera"
    assert normalize_baseline_text("a\u0301 b") == "á b"


def test_prefix_joining_only_targets_configured_prefixes():
    source = "el-kamera w-hom b-ideh l-yasar 3al-shasheh x-y"
    result = remove_selected_prefix_hyphens(source)
    assert result == "elkamera whom bideh lyasar 3alshasheh x-y"
