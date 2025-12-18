import cv2
import numpy as np
from pathlib import Path

# --- 設定パラメータ ---
TARGET_IMAGE_PATH = Path("your_image.jpg")
OUTPUT_IMAGE_PATH = Path("result_rectify.png")
DICT_TYPE = cv2.aruco.DICT_4X4_50

# マーカーID定義: 0(左上), 1(右上), 2(右下), 3(左下)
TARGET_IDS = [0, 1, 2, 3]

# 出力解像度 (A4縦 350dpi相当)
A4_WIDTH_PX = 2100
A4_HEIGHT_PX = 2970

def sort_corners(corners: tuple, ids: np.ndarray) -> np.ndarray | None:
    """
    検出されたマーカー情報から、指定されたID順に中心座標をソートして返す。
    """
    sorted_points = []
    
    for target_id in TARGET_IDS:
        index = np.where(ids.flatten() == target_id)[0]
        
        if len(index) == 0:
            print(f"Error: Marker ID {target_id} not found.")
            return None
            
        # 該当マーカーの四隅の座標を取得 (shape: 1, 4, 2 -> 4, 2)
        marker_corners = corners[index[0]][0]

        center = np.mean(marker_corners, axis=0)
        sorted_points.append(center)
    
    return np.array(sorted_points, dtype=np.float32)

def main() -> None:
    """
    メイン処理: 画像読み込み -> マーカー検出 -> 射影変換 -> 保存
    """

    if not TARGET_IMAGE_PATH.exists():
        print(f"Error: 対象画像が見つかりません ({TARGET_IMAGE_PATH})")
        return

    image = cv2.imread(str(TARGET_IMAGE_PATH))
    if image is None:
        print("Error: 画像の読み込みに失敗しました")
        return

    dictionary = cv2.aruco.getPredefinedDictionary(DICT_TYPE)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)
    
    if ids is None:
        print("Warning: マーカーが一つも検出されませんでした")
        return
        
    src_points = sort_corners(corners, ids)
    if src_points is None:
        print("Error: 必要なマーカーが揃っていません")
        return
        
    # 変換先の座標定義
    dst_points = np.array([
        [0, 0],                            # 左上
        [A4_WIDTH_PX, 0],                  # 右上
        [A4_WIDTH_PX, A4_HEIGHT_PX],       # 右下
        [0, A4_HEIGHT_PX]                  # 左下
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_points, dst_points)
    
    result_image = cv2.warpPerspective(image, M, (A4_WIDTH_PX, A4_HEIGHT_PX))

    cv2.imwrite(str(OUTPUT_IMAGE_PATH), result_image)
    print(f"補正画像を保存しました -> {OUTPUT_IMAGE_PATH}")

if __name__ == "__main__":
    main()
