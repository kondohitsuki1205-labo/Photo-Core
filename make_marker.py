import cv2
from pathlib import Path

# --- 設定値 ---
OUTPUT_DIR = Path("markers")
DICT_TYPE = cv2.aruco.DICT_4X4_50
MARKER_SIZE = 300
NUM_MARKERS = 4

def main() -> None:
    """
    定数設定に従い、ArUcoマーカー画像を生成してファイルに保存する。
    """
    # 使用する辞書の定義
    aruco_dict = cv2.aruco.getPredefinedDictionary(DICT_TYPE)
    
    # 保存先ディレクトリの準備（誤って削除しないよう、上書きではなく作成のみ）
    OUTPUT_DIR.mkdir(exist_ok=True)

    print(f"Generating {NUM_MARKERS} markers in '{OUTPUT_DIR}'...")

    for i in range(NUM_MARKERS):
        img = cv2.aruco.generateImageMarker(aruco_dict, i, MARKER_SIZE)
        
        # ファイル名の定義と保存
        save_path = OUTPUT_DIR / f"marker_{i}.png"
        cv2.imwrite(str(save_path), img)

    print("All done.")

if __name__ == "__main__":
    main()
