import cv2
from pathlib import Path
import sys

# --- 定数設定 ---
TARGET_IMAGE_PATH = Path("markers/marker_0.png")
OUTPUT_IMAGE_PATH = Path("result_detect.png")
DICT_TYPE = cv2.aruco.DICT_4X4_50

def main() -> None:
    """
    指定画像のArUcoマーカーを検出し、IDと枠線を描画して保存する。
    """
    
    # 物理的存在チェック
    if not TARGET_IMAGE_PATH.exists():
        print(f"Error: ファイルが見つかりません: {TARGET_IMAGE_PATH}", file=sys.stderr)
        return

    # 検出器の準備
    dictionary = cv2.aruco.getPredefinedDictionary(DICT_TYPE)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    # 画像としての有効性チェック
    image = cv2.imread(str(TARGET_IMAGE_PATH))
    if image is None:
        print(f"Error: 画像を開けませんでした（破損の可能性）: {TARGET_IMAGE_PATH}", file=sys.stderr)
        return
    
    # マーカーの周囲に余白を生成
    image = cv2.copyMakeBorder(image, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    # 処理実行
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)

    # 結果処理
    if ids is not None:
        print(f"Detected Marker IDs: {ids.flatten()}")
        cv2.aruco.drawDetectedMarkers(image, corners, ids)
        cv2.imwrite(str(OUTPUT_IMAGE_PATH), image)
        print(f"Result saved to: {OUTPUT_IMAGE_PATH}")
    else:
        print("No markers detected.")

if __name__ == "__main__":
    main()
