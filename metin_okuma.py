import cv2
import easyocr
from ultralytics import YOLO
import os
import numpy as np
import re  # YENİ: Metin filtreleme (Regex) için ekledik

print("OCR Modeli yükleniyor...")
reader = easyocr.Reader(['tr', 'en'])

model_yolu = 'runs/detect/train-4/weights/best.pt'
model = YOLO(model_yolu) 

test_klasoru = 'test_images/araçs'
resimler = [f for f in os.listdir(test_klasoru) if f.endswith(('.png', '.jpg', '.jpeg', '.PNG', '.JPG'))]

if len(resimler) == 0:
    print(f"Hata: '{test_klasoru}' klasöründe hiç resim bulunamadı!")
else:
    print(f"Toplam {len(resimler)} adet resim bulundu. İşlem başlatılıyor...\n")
    print("=" * 40)

    for resim_adi in resimler:
        img_path = os.path.join(test_klasoru, resim_adi)
        img = cv2.imread(img_path)
        
        print(f"İncelenen Dosya: {resim_adi}")

        if img is None:
            continue

        results = model(img)
        plaka_bulundu_mu = False

        for r in results:
            boxes = r.boxes
            if len(boxes) > 0:
                plaka_bulundu_mu = True
                
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                kirpilmis_plaka = img[y1:y2, x1:x2]

                # --- GÖRÜNTÜ İŞLEME (PREPROCESSING) ---
                buyutulmus = cv2.resize(kirpilmis_plaka, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                gri_plaka = cv2.cvtColor(buyutulmus, cv2.COLOR_BGR2GRAY)
                
                kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
                keskin_plaka = cv2.filter2D(gri_plaka, -1, kernel)

                _, net_plaka = cv2.threshold(keskin_plaka, 120, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
                cerceveli_plaka = cv2.copyMakeBorder(net_plaka, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 255, 255])

                # --- EASYOCR AYARLARI ---
                izin_verilen_karakterler = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                sonuc = reader.readtext(
                    cerceveli_plaka,
                    detail=0, 
                    allowlist=izin_verilen_karakterler,
                    mag_ratio=2.0,
                    contrast_ths=0.05
                )
                
                # Bütün okunanları birleştir ve boşlukları sil
                ham_metin = "".join(sonuc).replace(" ", "").upper()
                
                # --- YENİ: REGEX (AKILLI FİLTRE) BÖLÜMÜ ---
                # Kural: 2 rakam + 1-3 harf + 2-4 rakam dizilimini bul
                aranan_kural = r'\d{2}[A-Z]{1,3}\d{2,4}'
                eslesme = re.search(aranan_kural, ham_metin)
                
                print(f"--- SONUÇ ---")
                print(f"Kamera (Ham) Okuması: {ham_metin}") # Yapay zekanın gördüğü her şey
                
                if eslesme:
                    temiz_plaka = eslesme.group(0)
                    print(f"Sistemden Çıkan Plaka: {temiz_plaka} ✅") # Filtrelenmiş temiz plaka
                else:
                    print(f"Sistemden Çıkan Plaka: Format Uygunsuz (Filtreye Takıldı) ❌")
                    
                print(f"-------------")
                
                cv2.imshow(f"Plaka - {resim_adi}", cerceveli_plaka)

        if not plaka_bulundu_mu:
            print("Bu resimde plaka bulunamadı.")
            
        print(">>> Diğer resme geçmek için klavyeden BİR TUŞA BASIN...\n" + "=" * 40)
        cv2.waitKey(0) 
        cv2.destroyAllWindows()

print("Tüm resimler başarıyla incelendi!")