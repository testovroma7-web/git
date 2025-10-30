import cv2
import os
import xml.etree.ElementTree as ET  
import numpy as np

def load_annotations(annotations_path, image_name):
    """Загружает аннотации из XML файла"""
    try:
        file_base = os.path.splitext(image_name)[0]
        annotation_file = os.path.join(annotations_path, f"{file_base}.xml")
        
        if not os.path.exists(annotation_file):
            print(f"Аннотация не найдена: {annotation_file}")
            return []
            
        tree = ET.parse(annotation_file)
        root = tree.getroot()
        
        annotations = []
        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            if bndbox is None:
                continue
                
            try:
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                
                # Проверка валидности bounding box
                if xmin >= xmax or ymin >= ymax:
                    print(f"Некорректный bounding box в {annotation_file}: ({xmin}, {ymin}, {xmax}, {ymax})")
                    continue
                
                siz_status = obj.find('siz_status').text if obj.find('siz_status') is not None else 'unknown'
                name = obj.find('name').text if obj.find('name') is not None else 'object'
                
                annotations.append({
                    'bbox': [xmin, ymin, xmax-xmin, ymax-ymin],
                    'siz_status': siz_status,
                    'name': name
                })
            except (ValueError, AttributeError) as e:
                print(f"Ошибка при обработке bounding box в {annotation_file}: {e}")
                continue
                
        return annotations
    except Exception as e:
        print(f"Ошибка при загрузке аннотаций {annotations_path}/{image_name}: {e}")
        return []

def draw_annotations(image, annotations, color=(0, 255, 0), thickness=2, label=""):
    """Рисует аннотации на изображении"""
    for i, obj in enumerate(annotations):
        x, y, w, h = obj['bbox']
        
        # Рисуем bounding box
        cv2.rectangle(image, (x, y), (x+w, y+h), color, thickness)
        
        # Создаем текст для отображения
        status = obj.get('siz_status', 'unknown')
        name = obj.get('name', 'object')
        display_text = f"{label}{i}:{name}({status})" if label else f"{name}({status})"
        
        # Вычисляем размер текста для фона
        (text_width, text_height), baseline = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, thickness)
        
        # Рисуем фон для текста
        cv2.rectangle(image, (x, y-text_height-baseline), (x+text_width, y), color, -1)
        
        # Добавляем текст
        cv2.putText(image, display_text, (x, y-baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

def calculate_iou(bbox1, bbox2):
    """Вычисляет Intersection over Union для двух bounding boxes"""
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # Преобразуем в формат (x1, y1, x2, y2)
    box1 = [x1, y1, x1 + w1, y1 + h1]
    box2 = [x2, y2, x2 + w2, y2 + h2]
    
    # Вычисляем площадь пересечения
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Вычисляем объединение
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def compare_annotations(annotations1, annotations2, iou_threshold=0.5):
    """Сравнивает две аннотации и возвращает различия"""
    differences = []
    
    # Сравниваем количество аннотаций
    if len(annotations1) != len(annotations2):
        differences.append({
            'type': 'count_mismatch',
            'count1': len(annotations1),
            'count2': len(annotations2)
        })
    
    # Сравниваем попарно (если количество совпадает)
    min_len = min(len(annotations1), len(annotations2))
    for i in range(min_len):
        a1 = annotations1[i]
        a2 = annotations2[i]
        
        bbox1 = a1['bbox']
        bbox2 = a2['bbox']
        
        iou = calculate_iou(bbox1, bbox2)
        bbox_diff = iou < iou_threshold
        status_diff = a1.get('siz_status') != a2.get('siz_status')
        name_diff = a1.get('name') != a2.get('name')
        
        if bbox_diff or status_diff or name_diff:
            differences.append({
                'type': 'object_difference',
                'index': i,
                'bbox1': bbox1,
                'bbox2': bbox2,
                'status1': a1.get('siz_status'),
                'status2': a2.get('siz_status'),
                'name1': a1.get('name'),
                'name2': a2.get('name'),
                'iou': iou,
                'bbox_diff': bbox_diff,
                'status_diff': status_diff,
                'name_diff': name_diff
            })
    
    return differences

def show_images_with_annotations(path, annotations_path1, annotations_path2):
    """Основная функция для отображения изображений с аннотациями"""
    # Получаем список всех изображений в директории
    images = [f for f in os.listdir(path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    if not images:
        print("Изображения не найдены!")
        return
    
    images.sort()  # Сортируем для последовательного просмотра
    current_index = 0
    window_name = 'Image Viewer - Annotations Comparison'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 800)  # Фиксированный размер окна
    
    print("Управление:")
    print("A/← - предыдущее изображение")
    print("D/→ - следующее изображение") 
    print("Q/ESC - выход")
    print("F - найти следующее изображение с различиями")
    print("Зеленый - аннотации 1, Синий - аннотации 2, Красный - различия")
    print(f"Всего изображений: {len(images)}")
    
    while True:
        file_path = os.path.join(path, images[current_index])
        image = cv2.imread(file_path)
        
        if image is None:
            print(f"Не удалось загрузить изображение: {file_path}")
            current_index = (current_index + 1) % len(images)
            continue
            
        # Создаем копию изображения для рисования
        display_image = image.copy()
        
        # Загружаем аннотации
        annotations1 = load_annotations(annotations_path1, images[current_index])
        annotations2 = load_annotations(annotations_path2, images[current_index])
        
        # Рисуем аннотации разными цветами
        draw_annotations(display_image, annotations1, color=(0, 255, 0), thickness=2, label="A1")
        draw_annotations(display_image, annotations2, color=(255, 0, 0), thickness=2, label="A2")
        
        # Находим и рисуем различия
        differences = compare_annotations(annotations1, annotations2)
        
        # Рисуем линии между отличающимися bounding boxes
        for diff in differences:
            if diff['type'] == 'object_difference' and diff.get('bbox_diff'):
                x1, y1, w1, h1 = diff['bbox1']
                x2, y2, w2, h2 = diff['bbox2']
                
                # Рисуем красную линию между центрами
                center1 = (x1 + w1//2, y1 + h1//2)
                center2 = (x2 + w2//2, y2 + h2//2)
                cv2.line(display_image, center1, center2, (0, 0, 255), 2)
        
        # Создаем информационную панель
        info_y = 30
        line_height = 25
        
        # Информация о файле
        cv2.putText(display_image, f"Image: {images[current_index]} ({current_index+1}/{len(images)})", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        info_y += line_height
        
        # Информация об аннотациях
        cv2.putText(display_image, f"Annotations1: {len(annotations1)} (Green)", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        info_y += line_height
        
        cv2.putText(display_image, f"Annotations2: {len(annotations2)} (Blue)", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        info_y += line_height
        
        # Информация о различиях
        cv2.putText(display_image, f"Differences: {len(differences)}", 
                   (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        info_y += line_height
        
        # Детали различий
        for i, diff in enumerate(differences[:3]):  # Показываем первые 3 различия
            if diff['type'] == 'object_difference':
                info_text = f"Obj {diff['index']}: IoU={diff['iou']:.2f}"
                if diff['status_diff']:
                    info_text += f" Status:{diff['status1']}->{diff['status2']}"
                cv2.putText(display_image, info_text, 
                           (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                info_y += line_height
        
        if len(differences) > 3:
            cv2.putText(display_image, f"... and {len(differences)-3} more differences", 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Добавляем подсказки по управлению
        controls_y = image.shape[0] - 60
        cv2.putText(display_image, "Controls: A/D-Navigate, F-Find differences, Q-Quit", 
                   (10, controls_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Показываем изображение
        cv2.imshow(window_name, display_image)
        print(f"Показано изображение {current_index+1}/{len(images)}: {images[current_index]}")
        
        # Обработка клавиш с улучшенной логикой
        key = cv2.waitKey(0)
        
        if key == -1:
            # Нет нажатия клавиши, продолжаем
            continue
            
        key_code = key & 0xFF
        print(f"Нажата клавиша: {key_code} (char: {chr(key_code) if 32 <= key_code <= 126 else 'non-printable'})")
        
        if key_code == ord('q') or key_code == 27:  # 'q' или ESC для выхода
            print("Выход из программы...")
            break
        elif key_code == ord('a'):  # 'a' для предыдущего изображения
            current_index = (current_index - 1) % len(images)
            print(f"Переход к предыдущему изображению: {current_index+1}/{len(images)}")
        elif key_code == ord('d'):  # 'd' для следующего изображения
            current_index = (current_index + 1) % len(images)
            print(f"Переход к следующему изображению: {current_index+1}/{len(images)}")
        elif key_code == ord('f'):  # 'f' для поиска изображений с различиями
            print("Поиск изображений с различиями...")
            found = False
            start_index = current_index
            # Ищем вперед
            for i in range(1, len(images)):
                test_index = (start_index + i) % len(images)
                test_annotations1 = load_annotations(annotations_path1, images[test_index])
                test_annotations2 = load_annotations(annotations_path2, images[test_index])
                test_differences = compare_annotations(test_annotations1, test_annotations2)
                if test_differences:
                    current_index = test_index
                    found = True
                    print(f"Найдено изображение с различиями: {images[current_index]}")
                    break
            
            if not found:
                print("Изображений с различиями не найдено")
        elif key == 81:  # Стрелка влево
            current_index = (current_index - 1) % len(images)
            print(f"Стрелка влево: переход к {current_index+1}/{len(images)}")
        elif key == 83:  # Стрелка вправо
            current_index = (current_index + 1) % len(images)
            print(f"Стрелка вправо: переход к {current_index+1}/{len(images)}")
        else:
            print(f"Неизвестная клавиша: {key_code}")
    
    cv2.destroyAllWindows()

def generate_comparison_report(image_path, annotations_path1, annotations_path2, output_file="comparison_report.txt"):
    """Генерирует текстовый отчет о сравнении аннотаций"""
    images = [f for f in os.listdir(image_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Отчет сравнения аннотаций\n")
        f.write("=" * 50 + "\n\n")
        
        total_differences = 0
        images_with_differences = 0
        
        for image_name in images:
            annotations1 = load_annotations(annotations_path1, image_name)
            annotations2 = load_annotations(annotations_path2, image_name)
            differences = compare_annotations(annotations1, annotations2)
            
            if differences:
                images_with_differences += 1
                total_differences += len(differences)
                
                f.write(f"Изображение: {image_name}\n")
                f.write(f"Аннотаций 1: {len(annotations1)}, Аннотаций 2: {len(annotations2)}\n")
                f.write(f"Найдено различий: {len(differences)}\n")
                
                for diff in differences:
                    if diff['type'] == 'count_mismatch':
                        f.write(f"  - Разное количество аннотаций: {diff['count1']} vs {diff['count2']}\n")
                    elif diff['type'] == 'object_difference':
                        f.write(f"  - Объект {diff['index']}:\n")
                        if diff['bbox_diff']:
                            f.write(f"    BBox diff: IoU={diff['iou']:.3f}\n")
                        if diff['status_diff']:
                            f.write(f"    Status diff: {diff['status1']} -> {diff['status2']}\n")
                        if diff['name_diff']:
                            f.write(f"    Name diff: {diff['name1']} -> {diff['name2']}\n")
                f.write("\n")
        
        f.write("Сводка:\n")
        f.write(f"Всего изображений: {len(images)}\n")
        f.write(f"Изображений с различиями: {images_with_differences}\n")
        f.write(f"Всего различий: {total_differences}\n")
    
    print(f"Отчет сохранен в {output_file}")

if __name__ == "__main__":
    # УКАЖИТЕ ПРАВИЛЬНЫЕ ПУТИ ЗДЕСЬ:
    image_path = "image"  # Замените на реальный путь
    annotations_path1 = "praktika"  # Замените на реальный путь
    annotations_path2 = "praktika2"  # Замените на реальный путь
    
    # Проверка существования путей
    if not os.path.exists(image_path):
        print(f"ОШИБКА: Папка с изображениями не найдена: {image_path}")
        print("Убедитесь, что путь указан правильно!")
        exit()
    
    if not os.path.exists(annotations_path1):
        print(f"ОШИБКА: Первая папка с аннотациями не найдена: {annotations_path1}")
        print("Убедитесь, что путь указан правильно!")
        exit()
        
    if not os.path.exists(annotations_path2):
        print(f"ОШИБКА: Вторая папка с аннотациями не найдена: {annotations_path2}")
        print("Убедитесь, что путь указан правильно!")
        exit()
    
    print("Загрузка данных...")
    print(f"Изображения: {image_path}")
    print(f"Аннотации 1: {annotations_path1}")
    print(f"Аннотации 2: {annotations_path2}")
    
    # Генерируем отчет
    generate_comparison_report(image_path, annotations_path1, annotations_path2)
    
    # Показываем визуальное сравнение
    show_images_with_annotations(image_path, annotations_path1, annotations_path2)