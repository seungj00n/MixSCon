import argparse
import shutil
import pandas as pd
import random
from pathlib import Path
from collections import defaultdict

def create_cv_folders(base_path, csv_path, output_dir):
    """
    5-fold cross validation을 위한 폴더 구조 생성 및 데이터 분할

    Args:
        base_path (str): LUAD_Dataset 폴더의 경로
        csv_path (str): Round, Split, Class, Case, Counts 열을 포함한 CSV 경로
        output_dir (str): Round1~Round5 폴더를 생성할 경로
    """

    # CSV 파일 읽기
    df = pd.read_csv(csv_path)

    # 클래스 이름 매핑 (폴더명과 CSV의 클래스명 매칭)
    class_mapping = {
        '1_acinar': '1_acinar',
        '2_cribriform': '2_cribriform',
        '3_lepidic': '3_lepidic',
        '4_micropapillary': '4_micropapillary',
        '5_papillary': '5_papillary',
        '6_solid': '6_solid'
    }

    # 역매핑 (이미지 파일명의 라벨을 CSV 클래스와 매칭)
    label_to_class = {
        'Acinar': '1_acinar',
        'Cribriform': '2_cribriform',
        'Lepidic': '3_lepidic',
        'Micropapillary': '4_micropapillary',
        'Papillary': '5_papillary',
        'Solid': '6_solid'
    }

    base_path = Path(base_path)
    train_path = base_path / 'train'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Round별로 데이터 분할 정보 저장
    round_splits = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    # CSV 데이터를 Round별로 그룹화
    for _, row in df.iterrows():
        round_num = row['Round']
        split_type = row['Split']  # 'train' or 'val'
        class_name = row['Class']
        case_name = row['Case']
        counts = row['Counts']

        round_splits[round_num][split_type][class_name].append((case_name, counts))

    # 각 Round별로 폴더 생성 및 데이터 복사
    for round_num in range(1, 6):  # Round 1~5
        print(f"\n=== Processing Round {round_num} ===")

        # Round 폴더 생성
        round_folder = output_dir / f'Round{round_num}'
        round_folder.mkdir(exist_ok=True)

        # train, val 폴더 생성
        for split_type in ['train', 'val']:
            split_folder = round_folder / split_type
            split_folder.mkdir(exist_ok=True)

            # 각 클래스별 폴더 생성
            for class_name in class_mapping.keys():
                class_folder = split_folder / class_name
                class_folder.mkdir(exist_ok=True)

        # 데이터 복사
        for split_type in ['train', 'val']:
            print(f"Processing {split_type} data...")

            for class_name, cases in round_splits[round_num][split_type].items():
                src_class_folder = train_path / class_name
                dst_class_folder = round_folder / split_type / class_name

                if not src_class_folder.exists():
                    print(f"Warning: Source folder {src_class_folder} does not exist")
                    continue

                # 해당 클래스의 모든 이미지 파일 가져오기
                all_images = list(src_class_folder.glob('*.png'))

                for case_name, target_count in cases:
                    print(f"  Processing {case_name} ({class_name}): target {target_count} images")

                    # 해당 케이스의 이미지들 필터링
                    case_images = [img for img in all_images if img.name.startswith(f"{case_name}_")]

                    if len(case_images) == 0:
                        print(f"    Warning: No images found for case {case_name} in {class_name}")
                        continue

                    # target_count만큼 선택 (랜덤 샘플링)
                    if len(case_images) >= target_count:
                        selected_images = random.sample(case_images, target_count)
                    else:
                        print(f"    Warning: Only {len(case_images)} images available for {case_name}, but need {target_count}")
                        selected_images = case_images

                    # 선택된 이미지들 복사
                    for img_path in selected_images:
                        dst_path = dst_class_folder / img_path.name
                        shutil.copy2(img_path, dst_path)

                    print(f"    Copied {len(selected_images)} images for {case_name}")

        # 각 Round의 데이터 개수 확인
        print(f"\nRound {round_num} Summary:")
        for split_type in ['train', 'val']:
            total_images = 0
            split_folder = round_folder / split_type
            for class_folder in split_folder.iterdir():
                if class_folder.is_dir():
                    class_count = len(list(class_folder.glob('*.png')))
                    total_images += class_count
                    print(f"  {split_type}/{class_folder.name}: {class_count} images")
            print(f"  {split_type} total: {total_images} images")

def validate_split(csv_path, round_folders_base_path):
    """
    생성된 폴더 구조가 CSV 파일과 일치하는지 검증
    """
    df = pd.read_csv(csv_path)
    base_path = Path(round_folders_base_path)

    print("\n=== Validation ===")

    for round_num in range(1, 6):
        print(f"\nRound {round_num} Validation:")
        round_folder = base_path / f'Round{round_num}'

        # CSV에서 해당 Round의 정보 가져오기
        round_data = df[df['Round'] == round_num]

        for _, row in round_data.iterrows():
            split_type = row['Split']
            class_name = row['Class']
            case_name = row['Case']
            expected_count = row['Counts']

            # 실제 폴더에서 해당 케이스의 이미지 개수 확인
            class_folder = round_folder / split_type / class_name
            if class_folder.exists():
                case_images = list(class_folder.glob(f'{case_name}_*.png'))
                actual_count = len(case_images)

                status = "OK" if actual_count == expected_count else "MISMATCH"
                print(f"  {status} {split_type}/{class_name}/{case_name}: {actual_count}/{expected_count}")
            else:
                print(f"  MISMATCH Missing folder: {class_folder}")

def main():
    parser = argparse.ArgumentParser(
        description='Copy source PNG tiles into five folds using an existing split CSV.')
    parser.add_argument('--data-root', required=True, type=Path,
                        help='Source directory containing train/<class>/*.png.')
    parser.add_argument('--split-csv', required=True, type=Path,
                        help='CSV with Round, Split, Class, Case and Counts columns.')
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='Destination directory for Round1 through Round5.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Tile-sampling seed (default: 42); patient assignments come from the CSV.')
    args = parser.parse_args()
    if not (args.data_root / 'train').is_dir():
        parser.error('--data-root must contain a train directory.')
    if not args.split_csv.is_file():
        parser.error('--split-csv must be an existing file.')
    if any((args.output_dir / f'Round{fold}').exists() for fold in range(1, 6)):
        parser.error('--output-dir already contains Round folders; use a new destination.')
    random.seed(args.seed)
    create_cv_folders(args.data_root, args.split_csv, args.output_dir)
    validate_split(args.split_csv, args.output_dir)


if __name__ == '__main__':
    main()
