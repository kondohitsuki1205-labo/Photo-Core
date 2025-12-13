import cv2
import os

# マーカー設定（4x4）
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 保存先フォルダの設定
folder_name = "markers"
os.makedirs(folder_name, exist_ok=True)

# 4枚のマーカーを生成
for id_num in range(4):
    marker_image = cv2.aruco.generateImageMarker(dictionary, id_num, 300)
    
# フォルダを指定して保存
    save_path = f"{folder_name}/marker_{id_num}.png"
    cv2.imwrite(save_path, marker_image)
    print(f"{save_path} を保存しました")
