# SCPC input datasets

The repository includes the original SCPC `train.csv`, `validation.csv`, and `test.csv` files under each dataset directory. The training and baseline commands use these files by default. [Original SCPC split revision](https://github.com/FahadEbrahim/SCPC/tree/135afa02e7784da53f57dfdaf17e71ae0b4de28f/dataset)

| Directory | Dataset | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| [`conplag1/`](conplag1/) | ConPlag raw | 637 | 137 | 137 |
| [`conplag2/`](conplag2/) | ConPlag template-free | 637 | 137 | 137 |
| [`irplag/`](irplag/) | IR-Plag | 322 | 69 | 69 |
| [`progpedia19/`](progpedia19/) | Progpedia-19 | 1,501 | 322 | 322 |

The CSV pairing and split membership come from SCPC. Credit for the original datasets goes to their authors. [ConPlag and its CC BY 4.0 license](https://doi.org/10.5281/zenodo.7332790) · [IR-Plag dataset](https://github.com/oscarkarnalim/sourcecodeplagiarismdataset) · [IR-Plag Apache 2.0 license](LICENSE-IR-Plag.txt) · [Progpedia-19](https://doi.org/10.5281/zenodo.7449056)
