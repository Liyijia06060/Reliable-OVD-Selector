# Required resources

The Git repository and source archive include the trained Selector and exact original lexical bundle. All fitted estimator state is preserved. The Selector wrapper omits unpublished training/validation results and private paths; its release hash identifies this metadata-only export. The three lexical files remain byte-identical to the originals. No retraining or lexicon construction is required for the main method. Image inference additionally needs the external YOLO and CLIP weights below. No model is downloaded during inference.

| Resource | Suggested location | Preparation and availability |
|---|---|---|
| Selector | models/Selector.joblib | Included: original StandardScaler + LogisticRegression checkpoint with 17 ordered inputs. |
| YOLOv10n | models/local/yolov10n.pt | Obtain from [THU-MIG YOLOv10 releases](https://github.com/THU-MIG/yolov10/releases); follow that project's license and checkpoint instructions. |
| CLIP ViT-L/14@336px | models/local/open_clip_pytorch_model.bin | Use the OpenAI pretrained variant of OpenCLIP ViT-L-14-336. [OpenCLIP](https://github.com/mlfoundations/open_clip) and [OpenAI CLIP](https://github.com/openai/CLIP) describe acquisition and terms. The local archival checkpoint's exact provenance remains unconfirmed. |
| Original lexical bundle | assets/lexicons/lexicon_ViTL14_336_openai/{vocab.txt,T.npy,index.faiss} | Included: original vocabulary, normalized embeddings and FAISS index, with term order preserved. |
| Development/evaluation data | assets/local/ or any configured directory | Obtain [COCO](https://cocodataset.org/#download) images and annotations under their applicable terms. Only fixed image IDs are included here. |

The program validates 2,260 normalized vectors of dimension 768, matching FAISS contents and ordering. It preserves 35 nuisance names encoded by the original algorithm; an alternate bundle's 10 negative vectors are not substituted.

## Resource hashes

The bundled files match the release hashes below. The Selector hash reflects removal of result metadata, with trained parameters unchanged. YOLO/CLIP hashes identify external reference checkpoints; those weights are not redistributed here.

| File | SHA256 |
|---|---|
| Selector.joblib | 9a05050830e7c94c94a52915a254ea457da5d4bd709edb4c7184e18178fb6786 |
| yolov10n.pt | 61b91ffc99b284792dca49bf40216945833cc2a515e1a742954e6e9327cfc19e |
| open_clip_pytorch_model.bin | d8ddd1b9c9c84c6fc1524157ce776bdfc22e74f7083935acb020ebe8fddaa43b |
| vocab.txt | 141273682533c78b224ba9a425caf4649dafea95d49167d044315c8da6b34c79 |
| T.npy | 47658dc73b980d2e293a49f3152cede71abc9aa37872669b0cda28b1ad2eee0b |
| index.faiss | 5d82c96724fd5b53c2b88f0f6caab1d1dad05f17c8eba1584f392ed7ab52b97b |

For example, Get-FileHash models/Selector.joblib -Algorithm SHA256 checks local bytes. Joblib can execute code: load only a reviewed checkpoint. The loader accepts the known release hash by default; a retrained model needs its reviewed digest via --sha256 or selector.sha256. Dimension, class labels and exact feature order are checked independently.

The main checkpoint was serialized with scikit-learn 1.7.2, which is pinned in the package. Dedicated external selectors used 1.8.0 and need separate compatibility assessment. The tested CLIP tensor shapes match ViT-L/14-336, but shape does not prove weight provenance.

After preparing YOLO/CLIP weights and images, edit paths.local.yaml and run check-assets. The default Selector and FAISS paths already refer to the bundled files. Editable installs resolve these paths from the source checkout even outside its root. With a noneditable wheel, run from the downloaded repository root or pass a YAML config with explicit asset paths. The wheel contains code and protocol metadata; the repository and sdist contain the four release assets. These files are tracked by ordinary Git, without Git LFS.
