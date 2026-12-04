# Public data sources

The repository contains scripts and derived tables, not copies of the original participant datasets.

| Dataset | Record | Use in this project |
|---|---|---|
| NONAN GaitPrint | [Figshare DOI 10.6084/m9.figshare.27815034.v1](https://doi.org/10.6084/m9.figshare.27815034.v1) | Healthy older-adult gait trials and participant/trial metadata for the expanded repeated-day analysis. The current analysis selects G03/B01/T01–T03 on D01 and D02 for the 29 participants passing the stated release quality flags. |
| GAITEX | [Zenodo DOI 10.5281/zenodo.15729055](https://doi.org/10.5281/zenodo.15729055) | Synchronized wearable inertial and optical marker gait recordings used for paired-modality comparison and coordinate-input diagnostics. |
| Nordez 3D ultrasound MTU dataset | [Dataverse DOI 10.57745/TBCTLO](https://doi.org/10.57745/TBCTLO) | Static 3D-ultrasound whole-MTU measurements and marker/model records used for the limited Gait2392 geometry benchmark. |

Please retrieve data from the record pages, follow each dataset's own access and reuse terms, and retain the original metadata and checksums. The NONAN selective-download manifest in `outputs/nonan/nonan_selective_download_manifest.csv` records the targeted archive-member retrieval used for this analysis; it does not redistribute those source files.

The analysis uses the Gait2392 model already distributed in the repository under `models/`. The Nordez protocol records the model identity and SHA256 expected for the benchmark.
