"""T0 clean YOLOv8s training per PROTOCOL.md section 2. Usage: python train_T0.py SEED"""
import sys, time, json
from pathlib import Path
import torchvision
_cpu_nms = torchvision.ops.nms
def _nms_on_cpu(boxes, scores, iou_threshold):
    return _cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
torchvision.ops.nms = _nms_on_cpu
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

def main(seed):
    t0 = time.time()
    model = YOLO('F:/共享资产/UAV_SOD_无人机小目标/yolov8s.pt')
    model.train(data=str(HERE / 'visdrone_local.yaml'), epochs=100, imgsz=640, batch=16, workers=2, device=0,
                optimizer='SGD', lr0=0.01, weight_decay=0.0005, seed=seed, deterministic=True,
                project=str(HERE / 'runs'), name=f'T0_yolov8s_s{seed}', exist_ok=False, plots=False, verbose=True)
    (HERE / 'runs' / f'T0_yolov8s_s{seed}' / 'wallclock.json').write_text(json.dumps({'seconds': time.time() - t0}))

if __name__ == '__main__':
    main(int(sys.argv[1]))
