# InkMatch

Writer-independent handwriting verification: given two handwriting samples, estimate whether the same person wrote both.

## How it works

1. **Preprocessing (OpenCV, scikit-image):** Sauvola binarization, ruled-line and margin removal, deskewing, rejection of blank or printed input, 128x128 ink patches.
2. **Model (PyTorch, timm):** Siamese network with a pretrained MobileNetV3-Small backbone, mean and standard deviation patch pooling, 256-D embedding.
3. **Score:** `(cosine similarity + 1) / 2`, compared with a calibrated threshold.
4. **Training:** AdamW, binary cross-entropy with hard negative mining, 20 epochs.

## Dataset

[Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line): first 2,500 lines of the train split, 800 training pairs and 200 validation pairs.

## Results (saved notebook outputs)

| Model | Validation ROC-AUC |
| --- | --- |
| Fine-tuned | 0.702 |
| Pretrained backbone, no handwriting training | 0.753 |

The calibrated threshold in this run is 0.845. The presentation reports figures from a different run (AUC 0.715 vs 0.757).

## Known limitations

- The dataset provides no writer ID column, so the code groups every 5 consecutive lines as one writer. The train/validation split is therefore not guaranteed to be writer-disjoint.
- Fine-tuning did not beat the pretrained baseline on ROC-AUC.
- There is no separate test set; the threshold is chosen on the validation pairs.
- The automated tests use synthetic images.

## Running

The notebook was written for Google Colab. Open `ML.ipynb` and run the cells in order:

- The second and third code cells write `writer_verification2.py` and run its tests.
- The next cell trains the model and saves `writer_verifier.pth`, which is not stored in this repository.
- The upload demo that loads the saved checkpoint uses the trained model. The final patch-preview demo uses the untrained backbone.

To install dependencies elsewhere: `pip install -r requirements.txt`

## Files

| File | Contents |
| --- | --- |
| `ML.ipynb` | Code, training and evaluation |
| `InkMatch_Project_Report.pdf` | Project report |
| `InkMatch_Presentation.pptx` | Presentation slides |

## Authors

Dinas Pratap Singh and Raunak Mahajan, Thapar Institute of Engineering & Technology.
