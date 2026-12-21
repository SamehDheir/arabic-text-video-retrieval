import pandas as pd

from arabic_t2v.audit import audit_inputs


def test_audit_reports_order_mismatch(tmp_path):
    paragraph = pd.DataFrame({
        "video_id": ["a", "b"],
        "split": ["test", "test"],
        "english_paragraph": ["one", "two"],
        "msa_paragraph": ["واحد", "اثنان"],
        "palestinian_paragraph": ["واحد", "تنين"],
        "arabizi_clean_paragraph": ["wa7ad", "tnen"],
    })
    model = pd.DataFrame({
        "video_id": ["b", "a"],
        "english": ["two", "one"],
        "msa": ["اثنان", "واحد"],
        "palestinian": ["تنين", "واحد"],
        "arabizi": ["tnen", "wa7ad"],
    })
    p = tmp_path / "paragraphs.csv"
    m = tmp_path / "model.csv"
    paragraph.to_csv(p, index=False)
    model.to_csv(m, index=False)
    report = audit_inputs(p, model_input_csv=m)
    assert report["passed"] is False
    assert report["alignment_checks"]["paragraph_to_model_input_order"] is False
