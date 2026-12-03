# Lab Answers: Plant Species Detection with CNNs

## 1. Architecture & Fine-Tuning Comparison

| Metric             | Baseline CNN                                                                | MobileNetV2 (Fine-Tuned)           |
| ------------------ | --------------------------------------------------------------------------- | ---------------------------------- |
| Training Time (s)  | 552.6                                                                       | 267.1                              |
| Test Accuracy (%)  | 23.8                                                                        | 91.1                               |
| Most Confused Pair | Tulips → Dandelion (140 images; it predicts almost everything as dandelion) | Roses ↔ Tulips (9 + 7 = 16 errors) |

**Why fine-tune only the top layers with a small learning rate (1e-4)?**
The early layers of MobileNetV2 already detect generic features (edges, textures, shapes) that are useful for any image, so they stay frozen. Only the last layers, which are more task-specific, are adapted to flowers. The small learning rate makes tiny weight updates, so the pre-trained weights are adjusted slightly instead of being overwritten (no "catastrophic forgetting").

## 2. Data Augmentation & Pooling Trade-offs

**Why augment only the training set?**
Augmentation is a regularization technique: it creates varied versions of the training images to reduce overfitting. Validation and test sets must stay unmodified so they measure performance on real, unaltered images and give a fair, reproducible evaluation.

**GlobalAveragePooling2D vs Flatten:**
`Flatten` keeps every spatial value (about 18×18×128 ≈ 41,000 features here) and feeds them to the Dense layer, which needs many weights. `GlobalAveragePooling2D` averages each feature map into one value (only 128 features), so the model has far fewer parameters, is smaller, trains faster, and overfits less.

## 3. Confusion Matrix & Out-of-Distribution Behavior

- **Baseline CNN:** daisy and sunflowers had precision and recall of 0.0 (never predicted correctly); the model collapsed to predicting almost only dandelion (recall 1.0, precision 0.22).
- **MobileNetV2:** lowest precision is sunflowers (0.870) and lowest recall is roses (0.853), mostly confused with tulips. These classes look similar (colored petals, similar shapes and backgrounds).

**Why a probability distribution on unrelated photos?**
The final softmax layer always normalizes its outputs so they sum to 100%. The model has only 5 classes and no "none of the above" option, so it must spread 100% across the flower species, even for images it has never seen. A high probability does not mean the image is a flower, which is why the app uses a low-confidence warning.

##

Streamlit url : https://ceygqp2cxfklgy2pfjupyn.streamlit.app/
