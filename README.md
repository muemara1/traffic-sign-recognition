# 🚦 Traffic Sign Recognition & Detection: from training to deployment

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005ced?logo=onnx&logoColor=white)

**▶ [Try the live demo on Hugging Face](https://huggingface.co/spaces/muemara/traffic-sign-detection)**: upload a road photo and both models run in your browser.

Training a good classifier is the easy part. Car makers care about **size, speed and running without a big framework**. This project goes all the way from data to a standalone app: first a classifier for cropped signs, then a detector that finds the signs in a full road photo.

| Part | Data | Key result |
|---|---|---|
| [1. Classification](#1-classification-which-sign-is-it) | GTSRB, 43 classes, 39k images | **98.6%** test accuracy, INT8 model **3.6× smaller**, **0.21 ms** per image on 1 CPU thread |
| [2. Detection (YOLO)](#2-detection-where-are-the-signs-yolo) | GTSDB, 900 road photos | **99.2%** of signs found and correctly named, **95.7%** recall on tiny signs (< 24 px), runs with ONNX Runtime only |
| [3. Auxiliary signs + local LLM](#3-auxiliary-signs--a-local-llm-experiment) | Synset Signset Germany (rendered) + real photos | **97.6%** on unseen rendered scenes, **13 / 14** held-out real photos, the LLM can't change the decision |

📓 [`traffic_signs.ipynb`](traffic_signs.ipynb) · [`traffic_sign_detector.ipynb`](traffic_sign_detector.ipynb) · [`synset_aux_signs.ipynb`](synset_aux_signs.ipynb) · 📦 [`deploy/`](deploy/)

## 1. Classification: which sign is it?

![The 43 GTSRB classes](assets/traffic_sign_classes.png)

### What I did

- **Leak-free validation split by track.** GTSRB films every real sign 30 times from a moving car. A random split puts almost identical photos in both train and validation, so I split by *physical sign* instead.
- **Augmentation that keeps the meaning:** small rotations, shifts and light changes, but **no horizontal flips**, because a flipped "Keep right" *is* "Keep left".
- **A small CNN** (293k parameters, 3 conv blocks + global average pooling) with label smoothing and a cosine learning-rate schedule.
- **Deployment pipeline:** PyTorch → **ONNX** → **INT8 static quantization** (calibrated on training images), measured like an embedded device: 1 CPU thread, batch size 1, with warm-up.
- **A standalone predictor** ([`deploy/predict_sign.py`](deploy/predict_sign.py)) that needs only `onnxruntime`, `numpy` and `Pillow`. The preprocessing settings are saved in `labels.json`, so the device does exactly the same steps as training.

![Deployment results](assets/traffic_deployment.png)

| Version | Size | Latency (1 thread) | Test accuracy |
|---|---|---|---|
| PyTorch FP32 | 1161 KB | 5.45 ms | 98.57% |
| ONNX FP32 | 1175 KB | 0.50 ms | 98.57% |
| **ONNX INT8** | **325 KB** | **0.21 ms** | **98.58%** |

GTSRB images are already cropped around the sign, so a real car first needs a **detector** to find the signs in the camera frame. That's part 2.

## 2. Detection: where are the signs? (YOLO)

The classifier above needs a cropped sign. Part 2 finds the signs in a **whole 1360×800 camera frame** first, using a two-stage pipeline:

```
road photo ──► YOLO11n "where are the signs?" ──► crop (+10% border) ──► INT8 CNN "which sign?" ──► "Speed limit 120"
```

![Detection example](deploy/detection_example.jpg)

### What I did

- **Converted GTSDB** (German Traffic Sign Detection Benchmark) to YOLO format, including empty label files for photos with no sign, so the model also learns "nothing here".
- **Transfer learning:** fine-tuned YOLO11n (COCO-pretrained) as a 1-class "sign" detector for 50 epochs. The classifier from part 1 names the sign.
- **Small objects:** many signs are under 32 px wide. Training at **1024 px** instead of the default 640 keeps them visible. I measured recall **per sign size**, not only overall.
- **Framework-free deployment:** the detector is exported to ONNX. Letterboxing, box decoding and Non-Maximum Suppression are written in numpy, so the app ([`deploy/detect_signs.py`](deploy/detect_signs.py)) needs only `onnxruntime`, `numpy` and `Pillow`.

| Test set (300 unseen photos, 361 signs) | Result |
|---|---|
| Detector precision / recall | 0.975 / 0.978 |
| mAP50 / mAP50-95 | 0.989 / 0.863 |
| Recall, signs < 24 px · 24–32 px · > 32 px | 95.7% · 98.7% · 100% |
| End to end: found **and** correctly named | **358 / 361 (99.2%)**, 0 wrong names |
| Speed on a laptop CPU (1 · 4 threads) | 93 ms · 42 ms per frame (11 · 24 FPS) |

## 3. Auxiliary signs + a local LLM (experiment)

Auxiliary signs (*Zusatzzeichen*) change what the main sign means. "Car-sharing vehicles **frei**" under a no-stopping sign is an **exception**, while "car-sharing" **without** "frei" under a blue "P" **reserves** the space. This experiment trains the same small CNN on **Synset Signset Germany** (rendered images), tests it on real photos, and then lets a local LLM explain the result to a driver.

📓 [`synset_aux_signs.ipynb`](synset_aux_signs.ipynb)

### What I did

- **4 classes:** car-sharing *frei*, multi-occupancy *frei*, *bei Nässe* (when wet), and car-sharing **without** "frei". The dataset doesn't contain the last one, so I created it from the dataset's sign masks.
- **Leak-free split by scene:** every scene is rendered twice (Cycles and Ogre), and both renders always land on the same side of the split.
- **48×48 input** instead of 32×32, because the signs differ by small text. Same CNN as part 1 (288k parameters), still no flips.
- **Synthetic-to-real gap:** trained on rendered images only, the model recognised just ~2 of 7 real no-frei signs. Three seeds and an ensemble didn't help (bias, not variance). Adding a few real photos **for every class** (18 photos) fixed it, without letting the model learn the shortcut "looks like a real photo = no frei".
- **Controlled context test:** hiding everything above the sign (e.g. the blue "P") didn't change the predictions, so the model reads the sign itself.
- **CNN + local LLM (llama3.2 via Ollama), in three steps:**
  1. The LLM gets the official meaning in the prompt: it still reasoned wrong.
  2. Code decides, the LLM only rephrases: it reversed a correct decision while rephrasing it.
  3. **Final design:** the decision comes from tested rule functions and is shown **word for word**. The LLM only adds a closing line, and a guard throws that line away if it contains numbers or rule words. A wrong LLM sentence can't reach the driver.

```
photo ──► crop ──► CNN "which auxiliary sign?" ──► rule code "what does it mean for this driver?" ──► fixed sentence (+ LLM closing line, guarded)
```

| Test | Result |
|---|---|
| Unseen rendered scenes (800 images) | **97.6%** (Cycles 97.5%, Ogre 97.8%) |
| Held-out real photos (6 *when wet*, 8 car-sharing *no frei*) | **13 / 14** correct |
| Hiding the sign above (blue "P") | no-frei recall unchanged (100%) |

Real photos of these signs are rare (none at all for multi-occupancy, which has never been used on public roads), so the real-photo numbers are a sanity check, not a final accuracy. The CNN doesn't read the main sign yet; it's passed in by hand.

## Limits & next steps

- The classifier scored 100% on the found signs, but GTSRB and GTSDB come from the same research group, so the photos look alike. Expect lower accuracy on another country's signs or cameras.
- End-to-end precision is 87.5% at confidence 0.25, so a real system would raise the threshold or confirm a sign over several frames.
- Latency was measured on a laptop CPU; the next step is measuring on a Raspberry Pi.

## Try the deployed models

No PyTorch needed:

```bash
pip install onnxruntime numpy pillow
python deploy/predict_sign.py path/to/sign.png                    # a cropped sign
python deploy/detect_signs.py path/to/road.jpg --out result.jpg   # a full road photo
```

## Run the notebook

```bash
git clone https://github.com/muemara1/traffic-sign-recognition.git
cd traffic-sign-recognition
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# For an NVIDIA GPU, install the CUDA build of torch first (see pytorch.org)
pip install -r requirements.txt
jupyter notebook
```

**Data** (not stored in the repo):

| Notebook | Where to get it | Put it in |
|---|---|---|
| `traffic_signs.ipynb` | downloaded automatically by `torchvision.datasets.GTSRB` | `data/gtsrb/` |
| `traffic_sign_detector.ipynb` | [GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html), `FullIJCNN2013.zip` | `data/gtsdb/FullIJCNN2013/` |
| `synset_aux_signs.ipynb` | [Synset Signset Germany](https://radar.kit.edu/radar/en/dataset/dcc1znjxu7apx8rn) (classes 178–180); real photos are not included | `data/synset/`, real photos in `data/real_photos/` |

Part 9 of `synset_aux_signs.ipynb` needs [Ollama](https://ollama.com) running locally with `ollama pull llama3.2`.

> **AMD GPU note:** on ROCm under Windows, MIOpen may fail to compile its BatchNorm kernel.
> The notebooks set `torch.backends.cudnn.enabled = False` to use PyTorch's built-in kernels instead.

> **Training time:** the YOLO detector took about 4 hours (50 epochs) on an AMD Radeon 860M laptop GPU.
> The training cell skips training when `runs/gtsdb/yolo11n_signs/weights/best.pt` already exists; delete that folder to train again.

## Credits

- **Datasets:** [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) and [GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html), Ruhr-Universität Bochum; [Synset Signset Germany](https://arxiv.org/abs/2512.05936) (Fraunhofer).
- **Real auxiliary-sign photos:** Wikimedia Commons (CC BY / CC BY-SA) and Mapillary (CC BY-SA 4.0).
- **YOLO11:** [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

---

More of my work: [github.com/muemara1](https://github.com/muemara1)
