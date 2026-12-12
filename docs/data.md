# Data

No third-party receipt image is included in this repository. Some result files list document identifiers, labels or
short answer text from public datasets; each dataset's licence applies to them and to anything rebuilt from the data.

| Dataset | Source | Pinned version | Local file | Licence as stated by the source |
|---|---|---|---|---|
| ReceiptBench | [Hugging Face `T0rl/ReceiptBench`](https://huggingface.co/datasets/T0rl/ReceiptBench) | `2e20fb6c4a482f1b61d68cf250be297c49f196b5` | `runs/rb/downloads/ReceiptBench_image_v1.zip`, `ReceiptBench_json_v1.zip` | MIT (card metadata) |
| WildReceipt | [OpenMMLab archive](https://download.openmmlab.com/mmocr/data/wildreceipt.tar) | 185,323,520 bytes | `runs/dicl/downloads/wildreceipt.tar` | none stated |
| CORU question-answer set | [Hugging Face `abdoelsayed/CORU`](https://huggingface.co/datasets/abdoelsayed/CORU), `QA/test.zip` | `b032b74f26346da8c4c090d37079b51adbadcb6d` | `runs/dicl/downloads/coru-qa.zip` | CC BY 4.0 |
| FATURA v2 | [Zenodo 10371464](https://zenodo.org/records/10371464), `FATURA2.zip` | 690,717,658 bytes | `runs/dicl/downloads/fatura.zip` | CC BY 4.0 |
| SROIE | [Hugging Face `jsdnrs/ICDAR2019-SROIE`](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE) | `bffe40c26759f3376ec2b3ae9031dbba54cd587c` | prepared by an earlier study (see the README) | CC BY 4.0 |
| CORD-v2 | [Hugging Face `naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | `7f0115a4b758a71d6473b8d085751692da2fef98` | prepared by an earlier study (see the README) | CC BY 4.0 |

WildReceipt and CORU are used for evaluation and are not redistributed. ReceiptBench's licence tag does not cover the
images it copied from other datasets; check their licences before redistributing anything built from it.

Model repositories and pinned revisions are listed in [`configs/experiments/`](../configs/experiments/).
