"""Time one YOLOv8s epoch on VisDrone (clean) on the local RTX 2070 SUPER. Output stays in this folder."""
import time, json
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
data = HERE / 'visdrone_local.yaml'
data.write_text(
    "path: F:/共享资产/UAV_SOD_无人机小目标/datasets/visdrone\n"
    "train: images/train\nval: images/val\n"
    "names: {0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van, 5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor}\n",
    encoding='utf-8')
import torchvision
_cpu_nms = torchvision.ops.nms


def _nms_on_cpu(boxes, scores, iou_threshold):
    """torchvision here is a CPU build: run NMS on CPU, return indices on the input device."""
    return _cpu_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)


torchvision.ops.nms = _nms_on_cpu


def main():
    t0 = time.time()
    model = YOLO('F:/共享资产/UAV_SOD_无人机小目标/yolov8s.pt')
    model.train(data=str(data), epochs=1, imgsz=640, batch=16, workers=2, device=0, optimizer='SGD',
                lr0=0.01, weight_decay=0.0005, seed=42, project=str(HERE / 'runs'), name='epoch1',
                exist_ok=True, plots=False, verbose=True)
    total = time.time() - t0
    (HERE / 'timing.json').write_text(json.dumps({'total_seconds_incl_val_and_setup': total}), encoding='utf-8')
    print('TOTAL_SECONDS', round(total, 1))


if __name__ == '__main__':  # required on Windows for dataloader workers
    main()
