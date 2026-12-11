# Comparaison de pipelines de déploiement d'un modèle d'IA (CPU / GPU)

Ce TP compare quatre chaînes de déploiement d'un même modèle **ResNet-18 pré-entraîné sur ImageNet**,
de PyTorch jusqu'au matériel, sur Google Colab. Pour chacune, on mesure le débit, la latence, la précision Top-1
et, quand c'est possible, l'énergie consommée.

| # | Pipeline | Format | Middle level | Bas niveau | Matériel |
|---|---|---|---|---|---|
| CPU 1 | PyTorch → ONNX → OpenVINO | ONNX | OpenVINO Runtime 2026.5 | oneDNN | CPU Xeon 2,2 GHz (Colab) |
| CPU 2 | PyTorch → TorchScript | TorchScript figé | torch.jit.freeze | ATen / oneDNN | CPU Xeon 2,2 GHz (Colab) |
| GPU 1 | PyTorch → ONNX → TensorRT (FP16) | ONNX FP16 | TensorRT 11.5 | CUDA 13.0, cuDNN 9.29 | GPU Tesla T4 |
| GPU 2 | PyTorch → TorchScript | TorchScript figé | torch.jit.freeze | CUDA 13.0, cuDNN 9.29 | GPU Tesla T4 |

D'autres variantes ont aussi été mesurées pour expliquer les écarts : PyTorch eager, torch.compile en FP32 et FP16, et TensorRT FP32.
Leurs résultats apparaissent dans les notebooks et dans le rapport.

## Organisation du dépôt

Tous les fichiers sont à la racine du dépôt :

| Fichiers | Contenu |
|---|---|
| `01_CPU_ONNX_OpenVINO.ipynb` | Pipeline CPU n°1 |
| `02_CPU_TorchScript_torch_compile.ipynb` | Pipeline CPU n°2 (+ eager et torch.compile) |
| `03_GPU_ONNX_TensorRT.ipynb` | Pipeline GPU n°1 (FP16, + FP32) |
| `04_GPU_torch_compile.ipynb` | Pipeline GPU n°2 (TorchScript, + eager et torch.compile) |
| `05_Comparaison_graphiques.ipynb` | Comparaison des 4 pipelines et génération des graphiques |
| `*.json` | Mesures brutes de chaque pipeline (5 exécutions, résumé, prédictions) |
| `*.png`, `tableau_recapitulatif.csv` | Graphiques et tableau récapitulatif |
| `rapport_technique.pdf` | Rapport technique |
| `README.md` | Ce fichier |

## Protocole expérimental

Les conditions sont identiques pour les quatre pipelines :

- **Données** : les 50 premières images du jeu de test CIFAR-10.
- **Prétraitement** : redimensionnement bilinéaire de 32×32 vers 224×224, puis normalisation avec la moyenne et l'écart-type d'ImageNet.
- **Batch** : 10 images, soit 5 batchs, avec une forme fixe pour ONNX et TensorRT.
- **Répétitions** : 3 passages d'échauffement, puis 5 exécutions mesurées. Pour chaque indicateur, on calcule la moyenne, l'écart-type, le min, le max et le coefficient de variation (CV).
- **Temps mesuré** : de bout en bout pour chaque batch, y compris la copie vers le GPU et le retour des logits sur le CPU.
- **Énergie** : compteur NVML sur GPU. Sur CPU, Intel RAPL n'est pas accessible sur Colab, donc aucune mesure.
- **Classes** : ResNet-18 prédit 1000 classes ImageNet. Chaque classe CIFAR-10 est associée à un groupe de classes ImageNet (par exemple, les 118 races de chiens pour `dog`). Le modèle n'est pas ré-entraîné.

## Exécution

1. Ouvrir les notebooks dans Google Colab : environnement **CPU** pour les notebooks 01 et 02, **GPU T4** pour les notebooks 03 et 04.
2. Lancer *Exécution → Tout exécuter*. Chaque notebook enregistre ses mesures dans des fichiers `.json`.
3. Ouvrir le notebook 05, importer les fichiers JSON, puis tout exécuter. Il produit les graphiques `.png`.

Dépendances installées par les notebooks : `openvino`, `onnx`, `onnxscript`, `tensorrt-cu13` (ou `-cu12` selon la version CUDA de PyTorch), `nvidia-ml-py`.

## Principaux résultats

| Pipeline | Débit (img/s) | Latence / image (ms) | CV débit | Top-1 |
|---|---|---|---|---|
| CPU 1 – ONNX + OpenVINO | 17,8 ± 2,1 | 56,9 ± 7,5 | 12 % | 64 % |
| CPU 2 – TorchScript | 15,0 ± 2,4 | 68,4 ± 13,8 | 16 % | 64 % |
| GPU 1 – TensorRT FP16 | 2 089 ± 302 | 0,49 ± 0,07 | 14 % | 64 % |
| GPU 2 – TorchScript | 925 ± 16 | 1,08 ± 0,02 | 1,8 % | 64 % |

## Principales conclusions

- **Le matériel domine** : à chaîne logicielle identique, le GPU T4 est environ **62 fois** plus rapide que le CPU de Colab. Entre les deux meilleurs pipelines, le rapport atteint environ 117.
- **Les runtimes spécialisés l'emportent** : OpenVINO est 19 % plus rapide que TorchScript sur CPU, et TensorRT FP16 l'est 126 % de plus sur GPU. Ce dernier gain vient surtout du **FP16** : en FP32, TensorRT n'est que 17 % plus rapide que TorchScript.
- **Les compilateurs PyTorch apportent peu ici** : torch.compile n'améliore rien sur GPU avec des batchs de 10, et sur CPU il fait moins bien que TorchScript, pour 20 à 30 s de compilation.
- **Aucune dégradation des prédictions** : les quatre pipelines donnent la même classe ImageNet pour les 50 images (Top-1 CIFAR-10 de 64 % partout). En FP16, l'écart des logits monte à environ 7 × 10⁻², sans changer aucune prédiction.
- **Stabilité** : TorchScript GPU est très stable (CV de 1,8 %). Les mesures CPU sont perturbées par une exécution aberrante (machine virtuelle partagée), et TensorRT FP16 montre deux paliers dus à la montée en fréquence du GPU.
- **Énergie** : elle n'est mesurable que sur GPU, et reste imprécise car le compteur NVML est trop lent pour des exécutions de 20 à 55 ms. L'énergie par image suit le temps de calcul : TensorRT FP16 consomme environ 2 fois moins par image que TorchScript.

Le détail des analyses se trouve dans [`rapport_technique.pdf`](rapport_technique.pdf).
