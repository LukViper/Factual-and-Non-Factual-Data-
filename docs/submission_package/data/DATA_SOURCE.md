# Data Source

## Primary dataset
- **Name:** FEVER (Fact Extraction and VERification) — training split
- **Paper:** Thorne et al., *FEVER: a Large-scale Dataset for Fact Extraction and VERification*, NAACL-HLT 2018
- **Official site:** https://fever.ai/
- **Paper link:** https://aclanthology.org/N18-1074/
- **Local file used:** `/home/luk_viper/ML-Project/training_data.csv` (also mirrored as `Paper/project/converted_dataset.csv`)
- **Size:** ~22 MB CSV (under 50 MB; full file can be submitted). Sample CSV included for convenience.
- **License / terms:** Follow FEVER dataset terms on fever.ai

## Project label mapping
- `factual` = Supported ∪ Refuted (verifiable column value `factual` in project CSV)
- `non-factual` = NotEnoughInfo (`non-factual` in project CSV)

## Balanced experiment sizes
- 4k: 2,000 factual + 2,000 non-factual (seed 42)
- 67k: 33,567 + 33,567 (full balanced under majority-class cap)
