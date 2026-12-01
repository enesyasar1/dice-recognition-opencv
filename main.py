import sys

import cv2
import numpy as np

# ---- Ayarlar ----
CAMERA_INDEX = 0
LIGHT_DICE = True        # Açık renk zar + koyu noktalar ise True, tersi ise False
MIN_DIE_AREA = 2000      # Zarın piksel olarak en küçük alanı
MAX_DIE_AREA = 80000     # Zarın piksel olarak en büyük alanı


def find_dice(gray):
    """Görüntüdeki zarları (kare şeklindeki parlak/koyu bölgeleri) bulur."""
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    mode = cv2.THRESH_BINARY if LIGHT_DICE else cv2.THRESH_BINARY_INV
    _, th = cv2.threshold(blur, 0, 255, mode + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dice = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_DIE_AREA < area < MAX_DIE_AREA):
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(c)
        if w == 0 or h == 0:
            continue
        ratio = min(w, h) / max(w, h)
        fill = area / (w * h)
        if ratio > 0.7 and fill > 0.75:  # yaklaşık kare olmalı
            dice.append((area, c))

    dice.sort(key=lambda d: d[0], reverse=True)
    dice = [c for _, c in dice[:2]]                       # en büyük 2 zar
    dice.sort(key=lambda c: cv2.boundingRect(c)[0])       # soldan sağa sırala
    return dice


def count_pips(gray, die_contour):
    """Bir zarın üzerindeki noktaları sayar."""
    area = cv2.contourArea(die_contour)

    # Sadece zarın içini al (kenarları ve arka planı dışarıda bırak)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [die_contour], -1, 255, -1)
    k = max(3, int(0.12 * np.sqrt(area)) | 1)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))

    values = gray[mask > 0].reshape(-1, 1)
    if values.size == 0:
        return 0
    t, _ = cv2.threshold(values, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if LIGHT_DICE:
        pips = (gray <= t)
    else:
        pips = (gray > t)
    pips = (pips & (mask > 0)).astype(np.uint8) * 255

    contours, _ = cv2.findContours(pips, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    for c in contours:
        a = cv2.contourArea(c)
        p = cv2.arcLength(c, True)
        if p == 0:
            continue
        circularity = 4 * np.pi * a / (p * p)
        if 0.008 * area < a < 0.1 * area and circularity > 0.55:
            count += 1
    return count


def process(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dice = find_dice(gray)

    values = []
    for c in dice:
        n = count_pips(gray, c)
        valid = 1 <= n <= 6
        values.append(n if valid else None)

        x, y, w, h = cv2.boundingRect(c)
        color = (0, 255, 0) if valid else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, str(n if valid else "?"), (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    if len(values) == 2 and None not in values:
        text = f"Zarlar: {values[0]} ve {values[1]}  Toplam: {sum(values)}"
    else:
        text = f"Bulunan zar: {len(dice)}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    return frame


def main():
    # Resim ile test: python main.py zar.jpg
    if len(sys.argv) > 1:
        frame = cv2.imread(sys.argv[1])
        if frame is None:
            print("Resim açılamadı:", sys.argv[1])
            return
        cv2.imshow("Dice Reader", process(frame))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(CAMERA_INDEX)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Dice Reader", process(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
