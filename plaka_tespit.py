from ultralytics import YOLO

def main():
    model = YOLO('yolov8n.pt') 

    print("Eğitim başlıyor... Bu işlem bilgisayarının hızına göre biraz vakit alabilir.")
    results = model.train(
        data='data.yaml',   # Yolu düzelttik
        epochs=30,          
        imgsz=640,          
        device=0,       # Ekrankartı ile eğitiyoruz
        batch=8             
    )
    print("Eğitim tamamlandı! Eğitilmiş modelin 'runs/detect/train/weights/best.pt' yoluna kaydedildi.")

if __name__ == '__main__':
    main()