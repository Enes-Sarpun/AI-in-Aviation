# *Bu Python dosyası içerisinde veri çoğaltımını yapmamızda yardımcı olacak algoritma yer almaktadır.*
# Çalıştırma kodu -> python src\albumentation.py --input data --output data\augmented --copies 1

import os, cv2
import numpy as np
import albumentations as A
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import argparse

class Albumentation:
    def __init__(self):
        self.path = Path(__file__).resolve().parent.parent
    
    @staticmethod
    def get_snowy_transform(severity='medium'):
        params = {
            'low': dict(snow_point_range=(0.05, 0.15), brightness_coeff=2.0),
            'medium': dict(snow_point_range=(0.2, 0.35), brightness_coeff=2.5),
            'high': dict(snow_point_range=(0.4, 0.6), brightness_coeff=2.8)
        }[severity]
        return A.Compose([
            A.RandomSnow(**params, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=(-0.1, 0.0), p=0.5)
        ])

    @staticmethod
    def get_rainy_transform(severity='medium'):
        params = {
            'low': dict(slant_range=(-5, 5), drop_length=10, drop_width=1, drop_color=(180,180,180), blur_value=3, brightness_coefficient=0.9, rain_type='drizzle'),
            'medium': dict(slant_range=(-10, 10), drop_length=20, drop_width=1, drop_color=(150,150,150), blur_value=5, brightness_coefficient=0.8, rain_type='heavy'),
            'high': dict(slant_range=(-15, 15), drop_length=30, drop_width=2, drop_color=(120,120,120), blur_value=7, brightness_coefficient=0.7, rain_type='torrential')
        }[severity]
        return A.Compose([
            A.RandomRain(**params, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=(-0.15, 0.0), contrast_limit=(-0.1, 0.0), p=0.6)
        ])

    @staticmethod
    def get_dark_transform(severity='medium'):
        params = {
            'low': dict(brightness=(-0.2, -0.1), gamma=(80, 100)),
            'medium': dict(brightness=(-0.4, -0.2), gamma=(60, 80)),
            'high': dict(brightness=(-0.6, -0.4), gamma=(30, 60))
        }[severity]
        return A.Compose([
            A.RandomBrightnessContrast(brightness_limit=params['brightness'], contrast_limit=(-0.1, 0.1), p=1.0),
            A.RandomGamma(gamma_limit=params['gamma'], p=0.8),
            A.GaussNoise(std_range=(0.04, 0.16), per_channel=True, p=0.6)
        ])

    @staticmethod
    def get_foggy_transform(severity='medium'):
        params = {
            'low': dict(fog_coef_range=(0.1, 0.2), alpha_coef=0.08),
            'medium': dict(fog_coef_range=(0.2, 0.5), alpha_coef=0.10),
            'high': dict(fog_coef_range=(0.5, 0.8), alpha_coef=0.12)
        }[severity]
        return A.Compose([
            A.RandomFog(**params, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=(0.0, 0.1), contrast_limit=(-0.15, 0.0), p=0.5)
        ])

    WEATHER_TRANSFORMS = {'snowy': get_snowy_transform, 'rainy': get_rainy_transform, 'dark':  get_dark_transform, 'foggy': get_foggy_transform}
    print('Kütüphaneler ve fonksiyonlar hazır!')

    SELECTED_WEATHER = ['snowy', 'rainy', 'dark', 'foggy']
    SELECTED_SEVERITIES = ['low', 'medium', 'high']
    COPIES = 1

    @staticmethod
    def augment_dataset(input_dir, output_dir, weather_types, severities, copies=1):
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        if not input_path.exists():
            print(f"Girdi dizini bulunamadı: {input_path}")
            return
        output_path.mkdir(parents=True, exist_ok=True)

        # Girdideki tüm uygun uzantılı dosyaları bul
        # Çıktı klasörü girdinin içindeyse önceki çıktıları tekrar artırma
        image_files = [f for f in input_path.rglob('*') if f.is_file() and f.suffix.lower() in exts
                       and output_path.resolve() not in f.resolve().parents]

        if not image_files:
            print(f"'{input_dir}' içinde uygun formatta görüntü bulunamadı!")
            return

        batch_dir = output_path / datetime.now().strftime('%Y%m%d_%H%M%S')
        batch_dir.mkdir(parents=True, exist_ok=True)

        total = len(image_files) * len(weather_types) * len(severities) * copies
        print(f'{len(image_files)} adet kaynak görüntü bulundu: {[f.name for f in image_files]}')
        print(f'Üretilecek toplam veri: {total} görüntü\n')

        with tqdm(total=total, desc='Augmentasyon', colour='#4ade80') as pbar:
            for img_path in image_files:
                image = cv2.imread(str(img_path))
                if image is None:
                    print(f'HATA: {img_path} okunamadı, atlanıyor.')
                    pbar.update(len(weather_types) * len(severities) * copies)
                    continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                for weather in weather_types:
                    wdir = batch_dir / weather
                    wdir.mkdir(parents=True, exist_ok=True)
                    for sev in severities:
                        transform = Albumentation.WEATHER_TRANSFORMS[weather](severity=sev)
                        for i in range(copies):
                            aug = transform(image=image)['image']
                            out = cv2.cvtColor(aug, cv2.COLOR_RGB2BGR)
                            sfx = f'_{i}' if copies > 1 else ''
                            save_path = wdir / f'{img_path.stem}_{weather}_{sev}{sfx}{img_path.suffix}'
                            cv2.imwrite(str(save_path), out)
                            pbar.update(1)
        print('İşlem tamamlandı!')


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='Albumentation veri çoğaltma aracı')
    parser.add_argument('--input', '-i', default=str(root / 'data'), help='Girdi dizini (varsayılan: data/)')
    parser.add_argument('--output', '-o', default=str(root / 'data' / 'augmented'), help='Çıktı dizini (varsayılan: data/augmented)')
    parser.add_argument('--copies', '-c', type=int, default=1, help='Her kombinasyon için kopya sayısı')
    args = parser.parse_args()

    Albumentation.augment_dataset(args.input, args.output, Albumentation.SELECTED_WEATHER, Albumentation.SELECTED_SEVERITIES, args.copies)



# Finished.