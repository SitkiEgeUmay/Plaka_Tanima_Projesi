import os
import random
import shutil

# Kaynak klasörler (Kaggle'dan indirdiğin karma veriler)
images_dir = 'datasets/images'
labels_dir = 'datasets/labels'

# Hedef klasörler (YOLO'nun beklediği yapı)
train_images = 'datasets/train/images'
train_labels = 'datasets/train/labels'
val_images = 'datasets/val/images'
val_labels = 'datasets/val/labels'

# Gerekli klasörleri oluştur
for folder in [train_images, train_labels, val_images, val_labels]:
    os.makedirs(folder, exist_ok=True)

# Resim dosyalarını al ve rastgele karıştır
resimler = [f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
random.shuffle(resimler)

# %80 Eğitim (Train), %20 Doğrulama (Val) olarak indeksleri belirle
split_index = int(len(resimler) * 0.8)
train_resimler = resimler[:split_index]
val_resimler = resimler[split_index:]

def dosyalari_tasi(dosya_listesi, hedef_resim_klasoru, hedef_etiket_klasoru):
    for resim_adi in dosya_listesi:
        # 1. Resmi Taşı
        eski_resim_yolu = os.path.join(images_dir, resim_adi)
        yeni_resim_yolu = os.path.join(hedef_resim_klasoru, resim_adi)
        shutil.move(eski_resim_yolu, yeni_resim_yolu)

        # 2. Resme ait Etiket (.txt) dosyasını bul ve Taşı
        etiket_adi = os.path.splitext(resim_adi)[0] + '.txt'
        eski_etiket_yolu = os.path.join(labels_dir, etiket_adi)
        yeni_etiket_yolu = os.path.join(hedef_etiket_klasoru, etiket_adi)

        # Eğer o resme ait bir plaka etiketi varsa onu da taşı
        if os.path.exists(eski_etiket_yolu):
            shutil.move(eski_etiket_yolu, yeni_etiket_yolu)

print("Eğitim (Train) verileri taşınıyor...")
dosyalari_tasi(train_resimler, train_images, train_labels)

print("Doğrulama (Val) verileri taşınıyor...")
dosyalari_tasi(val_resimler, val_images, val_labels)

print("Harika! Veri seti YOLO formatına uygun olarak başarıyla ayrıldı.")