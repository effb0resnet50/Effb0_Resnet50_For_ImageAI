# EfficientNet-B0 and ResNet-50 fusion for detecting AI-generated images

Python package `fbaigi`, with the Colab notebook that runs three experiments on the Facebook partition of the TrueFake dataset.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/effb0resnet50/Effb0_Resnet50_For_ImageAI/blob/main/notebooks/effb0_resnet50_facebook_colab_v2_EN.ipynb)

| Experiment | Training data | Test data | Training runs | GPU hours (T4) |
| --- | --- | --- | --- | --- |
| P1 | real images and all eight generators | the same sources | 11 | 5.7 |
| P2 | real images, StyleGAN2 and SDXL | real images and the six other generators | 15 | 4.3 |
| P2b | real images, StyleGAN and SD 2.1 | real images and the six other generators | 9 | 1.9 |

## Running on free Google Colab

1. Open the notebook with the badge above and choose **Runtime → Change runtime type → T4 GPU**.
2. Optional check first (about 15 minutes): in cell 0 set `SMOKE = True`, `UPLOAD_FROM_COMPUTER = False` and `RESTORE_FROM_ZIP = False`, run all, then set them back. With `SMOKE = True` the data are synthetic and every figure carries a SMOKE TEST mark.
3. Check the settings in cell 0. **The notebook is saved with the settings of the authors' final run**, which reused the training runs of the first run (`RESTORE_FROM_ZIP = True`). For a run from scratch, uncheck `RESTORE_FROM_ZIP`.
4. **Runtime → Run all.** Cell 3 takes `Facebook.tar.gz` from your computer (`UPLOAD_FROM_COMPUTER`) or downloads it; if the Google Drive file has reached its daily download limit, the notebook explains how to use your own copy in Google Drive.
5. Without Google Drive, the browser downloads `fbaigi_progress_<run>.zip` after every finished training run (about 16 MB for EfficientNet-B0, 94 MB for ResNet-50 and 110 MB for K5). When the session limit is reached, the notebook stops with a message. In the next session choose **Runtime → Disconnect and delete runtime**, check `RESTORE_FROM_ZIP`, run all again, upload `Facebook.tar.gz` again and, in cell 3b, select all progress files at once. Finished training runs are not trained again; a run interrupted by a Colab disconnect is lost.
6. The browser downloads `paper_assets_P1.zip` when P1 is done and `paper_assets.zip` at the end: figures, CSV tables, `results.json`, `results_en.md`, test-set arrays and logs. Keep the progress files: they hold the trained networks.

| Setting (cell 0) | Saved value | Meaning |
| --- | --- | --- |
| `SMOKE` | `False` | synthetic data for a quick check of the setup |
| `RUN_P2`, `RUN_K5` | `True` | run protocol P2; train K5 |
| `USE_GOOGLE_DRIVE` | `False` | `False`: Google Drive is not opened and results are downloaded by the browser. `True`: checkpoints are saved to Google Drive after every epoch, and an interrupted run continues from the last saved epoch |
| `RESTORE_FROM_ZIP` | `True` | reuse finished training runs: cell 3b asks for the progress files (`fbaigi_progress_*.zip`; the first run's `fbaigi_tien_do_*.zip` are accepted too) |
| `SESSION_HOURS` | `2` | hours for this session (0 = no limit); no training run is started that cannot finish in time. Set it about half an hour below the time Colab gives you |
| `KEEP_ZIP_ON_DRIVE` | `True` | with `USE_GOOGLE_DRIVE` only: keep the data file on Google Drive for later sessions |
| `MANUAL_ZIP_PATH` | `""` | path of the data file, only if cell 3 does not find it by itself |
| `UPLOAD_FROM_COMPUTER` | `True` | upload `Facebook.tar.gz` from your computer in cell 3 (needed again in every new session) |
| `PARALLEL_TRAINING` | `"auto"` | train two models at once on one T4 GPU: `auto` turns it on if the benchmark in cell 6.0 shows that it is faster; the results do not depend on it |
| `RUN_P2B` | `True` | run the second held-out-generator split P2b |
| `P2B_TRAIN_GENERATORS` | `"StyleGAN + StableDiffusion2"` | training generators of P2b (StableDiffusion2 is SD 2.1) |
| `K5_SAME_ARCH` | `"both"` | K5 on two branches of one architecture: `both`, `resnet50`, `effb0` or `none` |
| `K5_SAME_PROTOCOLS` | `"P2"` | protocols of those runs: `P2` or `P1 + P2` |
## Running each experiment: P1, P2, P2b

Follow the steps above and use these values in cell 0. For a run from scratch, set `RESTORE_FROM_ZIP = False` in the first session. Leave the other settings at their saved values.

| Goal | `RUN_P2` | `RUN_P2B` | Notebook sections |
| --- | --- | --- | --- |
| P1 only | `False` | `False` | 0 to 6, 7b, 9 |
| P1, then P2 | `True` | `False` | 0 to 7, 7b, 9 |
| P1, then P2b | `False` | `True` | 0 to 7, 7b, 9 |
| All three | `True` | `True` | 0 to 7, 7b, 9 |

**P1 always comes first.** P2 and P2b reuse the learning rates selected in P1, and the notebook does not start them until P1 is done.

1. **P1.** Choose **Run all**. Section 6 selects the learning rates, trains the networks, and runs inference, fusion and the statistical tests. The browser downloads `paper_assets_P1.zip`.
2. **P2.** Set `RUN_P2 = True` and run all. In a new session, also set `RESTORE_FROM_ZIP = True` and choose `paper_assets_P1.zip` in cell 3b, together with any `fbaigi_progress_*.zip` files of P2. P2 includes six K5 runs on two branches of one architecture (`K5_SAME_ARCH = "both"`, `K5_SAME_PROTOCOLS = "P2"`).
3. **P2b.** Do the same with `RUN_P2B = True` and `P2B_TRAIN_GENERATORS = "StyleGAN + StableDiffusion2"`.

When every selected experiment is done, the browser downloads `paper_assets.zip`. `results.json` in that file holds the results under the keys `P1`, `P2` and `P2b`, and the tables are `table4_main_P1.csv`, `table4_main_P2.csv` and `table4_main_P2b.csv`. Networks that are trained again give slightly different numbers.

## Environment

The final run used Google Colab with a Tesla T4, Python 3.13.18 and CUDA 13.0. `requirements.txt` lists the exact library versions. Colab provides these packages, but its versions change over time. To use the package outside the notebook:

```bash
pip install -r requirements.txt
export PYTHONPATH=src
python -c "import fbaigi; print(fbaigi.__version__)"
```
