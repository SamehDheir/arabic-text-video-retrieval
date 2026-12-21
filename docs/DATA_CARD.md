# Data card

## Dataset identity

The study uses a processed test subset derived from DiDeMo and its Arabic-localized resource (DiDeMo-AR / AutoArabic). The local paragraph table contains one row per video and four aligned paragraph-level text forms:

- English
- Modern Standard Arabic (MSA)
- Palestinian Arabic
- Arabizi

The evaluated subset contains 1,003 video IDs. Each row includes the source and query-form columns and a held-out `test` split marker.

## Intended use

The data are used for research on text-to-video retrieval and query-form sensitivity. They are not intended for identity recognition, surveillance, profiling, or other unrelated sensitive purposes.

## Processing

The project reconstructs paragraph-level descriptions and preserves the exact normalized strings used as model inputs. The documented Arabizi normalization applies Unicode NFC, lowercase conversion, removal of Arabic combining marks, preservation of apostrophes, punctuation-to-space replacement, and whitespace collapse. It is validated against the supplied model-input CSV with exact row-wise matching for all 1,003 records.

The main evaluation contains one paragraph query per video and one whole-video candidate embedding per video. This is whole-video ranking, not temporal moment localization.

## Known limitations

- The test subset is a fixed 1,003-video slice, not a representative sample of all video topics, recording conditions, or Arabic-speaking communities.
- The available records do not establish a complete human validation protocol for semantic equivalence, dialect naturalness, and transliteration consistency across all 1,003 query representations.
- A single pretrained encoder is evaluated.
- Historical model revision and inference-precision metadata are incomplete for the original text/video arrays; see `REPRODUCIBILITY.md`.
- One test identifier found in an earlier processed CSV export had no corresponding JSON video record and was excluded from the exactly aligned 1,003-video benchmark; the original source export was preserved separately.

## Distribution and rights

The repository does not redistribute MP4 files. Local data and derived embeddings are kept outside public Git history by default. Before redistributing paragraph text, captions, embeddings, video-derived artifacts, or any source file, check the terms attached to the original DiDeMo source, the Arabic localization resource, and the relevant video owners. The repository code license, when selected, does not grant rights to third-party datasets or media.

## Recommended citation

Cite the original DiDeMo publication, AutoArabic/DiDeMo-AR, and the Clipstral model report when using these data or the encoder. Bibliographic details and source links are maintained in `EXPERIMENT_PROTOCOL.md` and the project README.
