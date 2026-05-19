import json
import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Solo estas categorias son defectos reales
DEFECTOS = {'mould', 'blemish', 'gangrene', 'greening', 'dark_style_remains', 'illness', 'artifact'}


def convertir(coco_json, imagenes_dir, salida_dir):
    with open(coco_json) as f:
        coco = json.load(f)

    cats = {c['id']: c['name'] for c in coco['categories']}
    img_info = {img['id']: img for img in coco['images']}

    anots_por_img = {}
    for ann in coco['annotations']:
        if cats[ann['category_id']] in DEFECTOS:
            anots_por_img.setdefault(ann['image_id'], []).append(ann)

    for split in ['train', 'val']:
        os.makedirs(f"{salida_dir}/images/{split}", exist_ok=True)
        os.makedirs(f"{salida_dir}/labels/{split}", exist_ok=True)

    items = list(img_info.values())
    train, val = train_test_split(items, test_size=0.2, random_state=42)

    con_defectos = sum(1 for i in items if i['id'] in anots_por_img)
    sin_defectos = len(items) - con_defectos
    print(f"Total: {len(items)} | con defectos: {con_defectos} | sin defectos (buenos): {sin_defectos}")

    for split, conjunto in [('train', train), ('val', val)]:
        for info in conjunto:
            fname = Path(info['file_name']).name
            shutil.copy(
                Path(imagenes_dir) / info['file_name'],
                Path(salida_dir) / 'images' / split / fname
            )

            label_path = Path(salida_dir) / 'labels' / split / (Path(fname).stem + '.txt')
            anots = anots_por_img.get(info['id'], [])
            w, h = info['width'], info['height']

            with open(label_path, 'w') as f:
                for ann in anots:
                    x, y, bw, bh = ann['bbox']
                    cx = (x + bw / 2) / w
                    cy = (y + bh / 2) / h
                    nw = bw / w
                    nh = bh / h
                    f.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

    print(f"Train: {len(train)} | Val: {len(val)}")
    print("Listo.")


if __name__ == '__main__':
    convertir(
        coco_json='lemon-dataset/data/lemon-dataset/annotations/instances_default.json',
        imagenes_dir='lemon-dataset/data/lemon-dataset',
        salida_dir='dataset_yolo'
    )
