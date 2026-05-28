# Glioma U-Net Segmentation Desktop App

Project ini berisi pipeline segmentasi glioma pada citra MRI otak menggunakan
U-Net berbasis PyTorch, dataset MRI yang sudah dianotasi dalam format COCO
Segmentation, dan aplikasi
desktop Python GUI untuk inferensi.

Aplikasi desktop memungkinkan user memilih satu gambar MRI, menjalankan model
segmentasi, lalu menampilkan overlay merah pada area yang diprediksi sebagai
glioma. Aplikasi juga memiliki filter post-processing untuk mengabaikan bercak
putih kecil yang sering muncul pada MRI sehat dan tidak cukup kuat untuk
dihitung sebagai glioma.

> Catatan: project ini untuk riset/prototipe, bukan alat diagnosis klinis.
> Hasil model perlu divalidasi oleh tenaga medis dan dataset yang lebih besar
> sebelum digunakan dalam konteks medis.

## Fitur

- Training U-Net dari anotasi COCO polygon.
- Dukungan split dataset `train`, `valid`, dan `test`.
- Training otomatis memakai CUDA/GPU jika tersedia.
- Evaluasi Dice dan IoU pada validation dan test set.
- GUI desktop Tkinter untuk inferensi gambar MRI.
- Overlay hasil segmentasi dan tombol simpan hasil.
- Build aplikasi Windows `.exe` dengan PyInstaller.
- Filter false positive kecil menggunakan connected-component filtering.

## Struktur Project

```text
.
├── train/                         # Dataset training COCO
│   ├── _annotations.coco.json
│   └── *.jpg
├── valid/                         # Dataset validasi COCO
│   ├── _annotations.coco.json
│   └── *.jpg
├── test/                          # Dataset test COCO
│   ├── _annotations.coco.json
│   └── *.jpg
├── coco_segmentation_dataset.py   # Loader dataset dan rasterisasi COCO polygon ke mask
├── unet_model.py                  # Arsitektur U-Net
├── train_unet.py                  # Script training dan evaluasi
├── glioma_gui.py                  # Aplikasi desktop inferensi
├── run_gui.ps1                    # Script PowerShell untuk menjalankan GUI
├── build_exe.ps1                  # Script build EXE Windows
├── requirements.txt
├── runs/unet_glioma/              # Output training lokal, tidak dipush
└── dist/GliomaDetector/           # Output aplikasi EXE lokal, tidak dipush
```

## Dataset

Sumber awal dataset dapat diunduh dari Kaggle:

```bash
#!/bin/bash
kaggle datasets download hamzahabib47/brain-cancer-detection-mri-images
```

Dataset yang dipush ke repository adalah hasil anotasi/export COCO
Segmentation pada folder `train`, `valid`, dan `test`. Setiap folder split
harus berisi file:

```text
_annotations.coco.json
```

Contoh struktur yang didukung:

```text
train/_annotations.coco.json
valid/_annotations.coco.json
test/_annotations.coco.json
```

`train` dipakai untuk pembelajaran model, `valid` dipakai untuk memilih
`best_model.pt`, dan `test` dipakai sekali setelah training selesai untuk
evaluasi akhir.

## Instalasi

Gunakan Python 3.12 atau versi kompatibel dengan PyTorch yang terpasang.

```powershell
python -m pip install -r requirements.txt
```

Untuk training GPU, pastikan PyTorch CUDA sudah aktif:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Pada mesin pengembangan project ini, training memakai:

```text
GPU: NVIDIA GeForce RTX 3050
CPU: Intel Core i5-12400F
```

## Training

Jalankan training:

```powershell
python train_unet.py --data-dir train --valid-dir valid --test-dir test --epochs 50 --batch-size 4 --image-size 256 --output-dir runs/unet_glioma
```

Jika `valid` dan `test` ada di sebelah folder `train`, argument tersebut juga
bisa dihilangkan:

```powershell
python train_unet.py --data-dir train --epochs 50 --batch-size 4 --image-size 256
```

Output utama:

```text
runs/unet_glioma/best_model.pt
runs/unet_glioma/last_model.pt
runs/unet_glioma/history.csv
runs/unet_glioma/metadata.json
runs/unet_glioma/test_metrics.json
runs/unet_glioma/preview.png
```

Model terbaik dipilih berdasarkan Dice score pada validation set.

## Hasil Training Terakhir

Training terakhir memakai split:

```text
train = 140 gambar
valid = 20 gambar
test  = 15 gambar
```

Metrik terbaik:

```text
Validation Dice = 0.9154
Validation IoU  = 0.8468
Test Dice       = 0.8218
Test IoU        = 0.7256
```

Metrik dapat berubah jika dataset, seed, epoch, threshold, atau parameter
post-processing diubah.

## Inferensi GUI

Jalankan aplikasi GUI dari source:

```powershell
python glioma_gui.py
```

Atau gunakan script PowerShell:

```powershell
.\run_gui.ps1
```

Langkah penggunaan:

1. Klik `Pilih Foto`.
2. Pilih gambar MRI otak.
3. Aplikasi menampilkan gambar input dan overlay hasil segmentasi.
4. Klik `Simpan Hasil` jika ingin menyimpan overlay.

Secara default aplikasi mencari model di:

```text
runs/unet_glioma/best_model.pt
```

Model lain dapat dipilih lewat tombol `Pilih Model`.

## Filter False Positive

Model segmentasi dapat memberi prediksi kecil pada bercak putih normal di MRI
sehat. Untuk mengurangi kasus tersebut, aplikasi menerapkan filter:

- membuang komponen mask yang terlalu kecil,
- mengecek luas minimum area komponen,
- mengecek rata-rata probabilitas komponen,
- mengecek probabilitas puncak komponen.

Parameter default disimpan di checkpoint model:

```text
threshold = 0.5
min_area_ratio = 0.003
min_component_area_ratio = 0.003
min_component_pixels = 80
min_component_mean_probability = 0.58
min_component_peak_probability = 0.75
```

Filter ini mengurangi false positive kecil, tetapi tidak menggantikan kebutuhan
data MRI sehat dalam training/test untuk evaluasi yang lebih kuat.

## Build EXE Lokal

Pastikan model sudah ada:

```text
runs/unet_glioma/best_model.pt
```

Lalu build:

```powershell
.\build_exe.ps1
```

Hasil build:

```text
dist/GliomaDetector/GliomaDetector.exe
```

Folder `dist/`, `build/`, file `.spec`, dan file `.exe` adalah output lokal dan
diabaikan oleh `.gitignore`, sehingga aplikasi desktop hasil build tidak ikut
dipush.

Jalankan aplikasi dari folder `dist/GliomaDetector`. Jangan memindahkan file
`.exe` sendirian karena dependency PyTorch dan model berada di folder
`_internal`.

## File Penting

- `train_unet.py`: training, validation, test evaluation, checkpoint saving.
- `glioma_gui.py`: GUI dan post-processing inferensi.
- `run_gui.ps1`: menjalankan GUI dari source.
- `unet_model.py`: model U-Net.
- `coco_segmentation_dataset.py`: loader COCO dan pembuatan mask dari polygon.
- `build_exe.ps1`: build aplikasi Windows.

## Batasan

- Dataset relatif kecil, sehingga generalisasi ke MRI dari scanner/protokol lain
  belum dijamin.
- Dataset sehat/normal sebaiknya ditambahkan agar false positive bisa dievaluasi
  lebih objektif.
- Split MRI idealnya dilakukan berdasarkan pasien, bukan acak per gambar, untuk
  menghindari data leakage.
- Output aplikasi adalah prediksi model, bukan diagnosis.

## Lisensi

Project ini dirilis dengan lisensi MIT. Lihat file [LICENSE](LICENSE).
