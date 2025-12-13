import cv2

# マーカー設定（4x4）
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 4枚のマーカーを生成して保存
for id_num in range(4):
    marker_image = cv2.aruco.generateImageMarker(dictionary, id_num, 300)
    filename = f"marker_{id_num}.png"
    cv2.imwrite(filename, marker_image)
    print(f"{filename} を保存しました")