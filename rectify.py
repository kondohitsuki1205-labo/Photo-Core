import cv2
import numpy as np
from pathlib import Path

# --- 設定パラメータ---
TARGET_IMAGE_PATH = Path("markers/test_image.jpg")
OUTPUT_IMAGE_PATH = Path("result_rectify.png")
DICT_TYPE = cv2.aruco.DICT_4X4_50

# 出力解像度 (A4縦 350dpi相当)
A4_WIDTH_PX = 2100 - 1
A4_HEIGHT_PX = 2970 - 1

def get_outer_corners_geometrically(corners: tuple[np.ndarray, ...] | list[np.ndarray]) -> np.ndarray | None:
    """
    IDや向きに関係なく「左上・右上・右下・左下」のマーカーの「最も外側の角」を特定する。
    """
    # corners構造: [マーカー数, 1, 4, 2] -> [マーカー数, 4, 2]
    markers = [c[0] for c in corners]
    
    # マーカー毎の中心点、および全マーカーの重心を算出
    marker_centers = np.array([np.mean(m, axis=0) for m in markers])
    group_center = np.mean(marker_centers, axis=0)

    
    sorted_markers = [None] * 4
    
    for i, center in enumerate(marker_centers):
        dx = center[0] - group_center[0]
        dy = center[1] - group_center[1]
        
        if dx <= 0 and dy <= 0:   # 左上
            sorted_markers[0] = markers[i]
        elif dx > 0 and dy <= 0:  # 右上
            sorted_markers[1] = markers[i]
        elif dx > 0 and dy > 0:   # 右下
            sorted_markers[2] = markers[i]
        elif dx <= 0 and dy > 0:  # 左下
            sorted_markers[3] = markers[i]

    if any(m is None for m in sorted_markers):
        print("Error: マーカーの配置が歪みすぎていて自動整列できませんでした")
        return None

    # 各マーカー内で「重心から一番遠い角」を選択（回転対応）
    final_corners = []
    for marker_points in sorted_markers:
        distances = [np.linalg.norm(pt - group_center) for pt in marker_points]
        final_corners.append(marker_points[np.argmax(distances)])

    return np.array(final_corners, dtype=np.float32)

def main() -> None:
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

    if ids is None or len(ids) != 4:
        print(f"Error: マーカーが4つ検出されませんでした。(検出数: {0 if ids is None else len(ids)})")
        return
  
    src_points = get_outer_corners_geometrically(corners)
    if src_points is None:
        print("Error: 必要なマーカーが揃っていません")
        return

    # 変換先の座標定義
    dst_points = np.array([
        [0, 0],
        [A4_WIDTH_PX, 0],
        [A4_WIDTH_PX, A4_HEIGHT_PX],
        [0, A4_HEIGHT_PX]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_points, dst_points)
    result_image = cv2.warpPerspective(image, M, (A4_WIDTH_PX, A4_HEIGHT_PX))

    if not cv2.imwrite(str(OUTPUT_IMAGE_PATH), result_image):
        print(f"Error: 画像の保存に失敗しました: {OUTPUT_IMAGE_PATH}")
        return
        
    print(f"補正画像を保存しました: {OUTPUT_IMAGE_PATH.resolve()}")

if __name__ == "__main__":
    main()
