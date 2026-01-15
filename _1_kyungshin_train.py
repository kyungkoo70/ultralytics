from ultralytics import YOLO
import argparse


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train YOLO model.')
    parser.add_argument('--mode', type=str, required=True, choices=['normal', 'blurred', 'pretrained'], 
                        help="Mode of training: 'normal', 'blurred', or 'pretrained'")
    args = parser.parse_args()

    MODE = args.mode
    assert MODE in ['normal', 'blurred', 'pretrained'], "MODE must be either 'normal', 'blurred', or 'pretrained'"

    # Load a pretrained YOLO11n model
    model = YOLO("yolo11s.pt")

    if MODE == 'normal':
        #
        # 정상 이미지 1280x704, 100에폭, 배치16, kyungshin.yaml 데이터셋으로 학습
        #
        results = model.train(data="kyungshin.yaml", 
                            epochs=10000, 
                            batch=0.4, 
                            scale=0.0,  
                            mosaic=0.0,
                            mixup=0.0,  
                            copy_paste=0.0,  
                            device="0",
                            imgsz=640,
                            rect=True,
                            name='kj_kyungshin_1280x704_normal_v1',
                            max_det=4,
                            translate=0.0,
                            fliplr=0.0,
                            exist_ok = True,  # 기존 디렉토리 덮어쓰기
                            val = False,       # 학습 중에 validation 수행 안함
                            workers=8,
                            )
    elif MODE == 'blurred':
        #
        # 레이블링된 이외 지역은 블러링한 이미지로 학습
        #
        results = model.train(data="kyungshin_blurred.yaml", 
                            epochs=10000, 
                            batch=0.4, 
                            scale=0.0,  # S:0.9; M:0.9; L:0.9; X:0.9
                            mosaic=0.0,
                            mixup=0.0,  # S:0.05; M:0.15; L:0.15; X:0.2
                            copy_paste=0.0,  # S:0.15; M:0.4; L:0.5; X:0.6
                            device="0",
                            imgsz=640,
                            rect=True,
                            name='kj_kyungshin_1280x704_blurred_v1',
                            max_det=4,
                            translate=0.0,
                            fliplr=0.0,
                            exist_ok = True,  # 기존 디렉토리 덮어쓰기
                            val = False,      # 학습 중에 validation 수행 안함
                            workers=8,
                            )

    elif MODE == 'pretrained':  
        #
        # 사전학습된 모델로 추가 학습을 하려면, model을 만들 때부터, 마지막에 'last.pt'를 지정해야 함
        #
        model = YOLO("runs/detect/kj_kyungshin_1280x704_blurred_v2/weights/last.pt")
        results = model.train(
                            data="kyungshin_blurred.yaml", 
                            epochs=400, 
                            batch=0.7, # GPU 메모리에 맞게 자동 설정
                            scale=0.0,  
                            mosaic=0.0,
                            mixup=0.0,  
                            copy_paste=0.0,  
                            device="0",
                            imgsz=640,
                            rect=True,
                            name='kj_kyungshin_1280x704_blurred_v3',
                            max_det=4,
                            translate=0.0,
                            fliplr=0.0,
                            exist_ok = True,  # 기존 디렉토리 덮어쓰기
                            val = False,       # 학습 중에 validation 수행 안함
                            # pretrained=True,
                            workers=4,
                            lr0=3.66765e-06,
                            lrf=1.0,
                            cos_lr=False
                            )