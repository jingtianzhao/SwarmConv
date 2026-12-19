import argparse
import datetime
import json
import os
import re
import colorsys
from pathlib import Path
# 与 train.py 选择同一个模型，并修改下面的 DEFAULT_MODEL_PATH（或使用 --model_path）。
from nets.python5_11_down import RDIANDownsample, SharedContextSparseCDF
LAUNCH_DIR          = os.getcwd()
DEFAULT_MODEL_PATH  = 'logs/UAV2021-paper5-v11-P3-7k1d-512-40ep-sparsecdf-shared-context/best_epoch_weights.pth'
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm
from utils.utils import (cvtColor, get_classes, history_image_paths,
                         preprocess_input, resize_image, show_config)
from utils.utils_bbox import decode_outputs, non_max_suppression

# 0: detect + evaluate, 1: detect only, 2: evaluate an existing eval_results.json
map_mode            = 0

# name -> (cocoGt_path, dataset_img_path). The key is also the weight-folder prefix.
DATASETS = {
    'multi-UAV' : ('/home/jingtianzhao/datasets/detection/multi-UAV/multiframe/annotations/instances_val.json',
                   '/home/jingtianzhao/datasets/detection/multi-UAV/multiframe/'),
    'DMIST'     : ('/home/jingtianzhao/datasets/detection/DMIST/60_coco_val.json',
                   '/home/jingtianzhao/datasets/detection/DMIST/'),
    'UAV2021'   : ('/home/jingtianzhao/datasets/00_orignal/UAV2021_yolo/multiframe/annotations/instances_val.json',
                   '/home/jingtianzhao/datasets/00_orignal/UAV2021_yolo/multiframe'),
    # file_name in these two COCO files is already an absolute path.
    'BAMBI'     : ('/home/jingtianzhao/datasets/detection/BAMBI/infrared/adopted/final/annotations/instances_val.json',
                   '/home/jingtianzhao/datasets/detection/BAMBI/infrared/adopted/final/'),
    'BU-TIV'    : ('/home/jingtianzhao/datasets/detection/BU-TIV/adopted/annotations/instances_val.json',
                   '/home/jingtianzhao/datasets/detection/BU-TIV/adopted/'),
}
DATASET_MODELS = {
    'DMIST': (RDIANDownsample, 3),
    'multi-UAV': (SharedContextSparseCDF, 1),
    'UAV2021': (SharedContextSparseCDF, 1),
    'BAMBI': (SharedContextSparseCDF, 1),
    'BU-TIV': (SharedContextSparseCDF, 1),
}
# Detections kept per image, also used as COCO maxDets. BU-TIV val has up to 153
# targets per image (mean 104), so the default of 100 would cap its recall.
DATASET_MAX_DETECTIONS = {
    'BU-TIV': 300,
}

class MAP_vid(object):
    model_class = SharedContextSparseCDF
    _defaults = {

        "model_path"        : DEFAULT_MODEL_PATH,
        "kernel_size"       : 7,
        "dilation"          : 1,
        "classes_path"      : 'model_data/classes.txt',

        "input_shape"       : [512, 512],

        "phi"               : 's',

        "confidence"        : 0.001,

        "nms_iou"           : 0.65,

        "max_detections"    : 100,  # COCO maxDets, applied after score-sorted NMS.

        "letterbox_image"   : False,

        "cuda"              : torch.cuda.is_available(),
    }

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

        self.class_names, self.num_classes  = get_classes(self.classes_path)

        hsv_tuples = [(x / self.num_classes, 1., 1.) for x in range(self.num_classes)]
        self.colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
        self.colors = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), self.colors))
        self.generate()

        show_config(**{name: getattr(self, name) for name in self._defaults})

    def generate(self, onnx=False):
        self.net    = self.model_class(self.num_classes, num_frame=5, kernel_size=self.kernel_size,
                                      dilation=self.dilation, **getattr(self, 'model_kwargs', {}))
        device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net.load_state_dict(torch.load(self.model_path, map_location=device), strict=True)
        self.net    = self.net.eval()
        #
        # self.net.neck.offset_mode = "zero"
        #
        print('{} model, and classes loaded.'.format(self.model_path))
        if not onnx:
            if self.cuda:
                self.net = nn.DataParallel(self.net)
                self.net = self.net.cuda()

    def detect_image(self, image_id, images, results, category_ids=None):

        image_shape = np.array(np.shape(images[0])[0:2])

        images       = [cvtColor(image) for image in images]

        image_data  = [resize_image(image, (self.input_shape[1],self.input_shape[0]), self.letterbox_image) for image in images]

        image_data = [np.transpose(preprocess_input(np.array(image, dtype='float32')), (2, 0, 1)) for image in image_data]

        image_data = np.stack(image_data, axis=1)

        image_data  = np.expand_dims(image_data, 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            outputs = self.net(images)
            outputs = decode_outputs(outputs, self.input_shape)

            outputs = non_max_suppression(outputs, self.num_classes, self.input_shape,
                        image_shape, self.letterbox_image, conf_thres = self.confidence, nms_thres = self.nms_iou)

            if outputs[0] is None:
                return results

            top_label   = np.array(outputs[0][:, 6], dtype = 'int32')
            top_conf    = outputs[0][:, 4] * outputs[0][:, 5]
            top_boxes   = outputs[0][:, :4]

        if category_ids is None:
            category_ids = clsid2catid  # Legacy callers can still set the module-level mapping.
        for i, c in enumerate(top_label[:self.max_detections]):
            result                      = {}
            top, left, bottom, right    = top_boxes[i]

            result["image_id"]      = int(image_id)
            result["category_id"]   = category_ids[c]
            result["bbox"]          = [float(left),float(top),float(right-left),float(bottom-top)]
            result["score"]         = float(top_conf[i])
            results.append(result)
        return results

# def get_history_imgs(line):
#     dir_path = line.replace(line.split('/')[-1],'')
#     file_type = line.split('.')[-1]
#     index = int(line.split('/')[-1][:-4])

#     return [os.path.join(dir_path, "%06d.%s" % (max(id, 1), file_type)) for id in range(index - 4, index + 1)]


def get_history_imgs(line):
    return [str(path) for path in history_image_paths(line, 5)]


def parse_args():
    parser = argparse.ArgumentParser(description='COCO evaluation; metrics are saved next to the weights.')
    parser.add_argument('--model_path', default=DEFAULT_MODEL_PATH)
    parser.add_argument('--dataset', choices=tuple(DATASETS), default=None,
                        help='default: taken from the weight folder name')
    parser.add_argument('--kernel_size', type=int, default=None,
                        help='default: <K>k<D>d in the weight folder name, else 7')
    parser.add_argument('--dilation', type=int, default=None,
                        help='default: <K>k<D>d in the weight folder name, else the dataset default')
    parser.add_argument('--map_mode', type=int, choices=(0, 1, 2), default=map_mode)
    return parser.parse_args()


def resolve_run(args):
    """Fill dataset / kernel_size / dilation from the weight folder name."""
    model_path = args.model_path
    # A relative path is taken from the directory the command was typed in.
    if not os.path.isabs(model_path) and os.path.exists(os.path.join(LAUNCH_DIR, model_path)):
        model_path = os.path.join(LAUNCH_DIR, model_path)
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f'Weights not found: {model_path}')
    folder = os.path.basename(os.path.dirname(model_path))
    run_folder = next((p.name for p in Path(model_path).parents if p.name.startswith(tuple(DATASETS))), folder)
    dataset = args.dataset
    if dataset is None:
        dataset = next((name for name in DATASETS if run_folder.startswith(name)), None)
        if dataset is None:
            raise ValueError(f"Cannot tell the dataset from the folder name '{folder}'; "
                             f"pass --dataset {{{', '.join(DATASETS)}}}")
    match = re.search(r'(\d+)k(\d+)d', folder) or re.search(r'(\d+)k(\d+)d', run_folder)
    kernel_size = args.kernel_size if args.kernel_size is not None else (int(match.group(1)) if match else 7)
    dilation = args.dilation if args.dilation is not None else (int(match.group(2)) if match else DATASET_MODELS[dataset][1])
    return model_path, dataset, kernel_size, dilation


def summarize_metrics(cocoEval):
    """Precision / Recall / F1 at IoU=0.5 (same definition as before) and COCO mAP."""
    precision_50 = cocoEval.eval['precision'][0, :, 0, 0, -1]
    recall_50 = float(cocoEval.eval['recall'][0, 0, 0, -1])
    reached = int(recall_50 * 100)
    precision = float(np.mean(precision_50[:reached])) if reached > 0 else 0.0
    f1 = 2 * precision * recall_50 / (precision + recall_50) if precision + recall_50 > 0 else 0.0
    metrics = {
        'Precision' : precision,
        'Recall'    : recall_50,
        'F1'        : f1,
        'mAP50'     : float(cocoEval.stats[1]),
        'mAP50:95'  : float(cocoEval.stats[0]),
    }
    return metrics, precision_50


def save_metrics(save_dir, weight_name, metrics, info):
    stem = os.path.splitext(weight_name)[0]
    record = dict(info)
    record.update(metrics)
    with open(os.path.join(save_dir, stem + '_metrics.json'), 'w') as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    txt_path = os.path.join(save_dir, stem + '_metrics.txt')
    with open(txt_path, 'w') as f:
        for key, value in info.items():
            f.write('%-12s: %s\n' % (key, value))
        f.write('-' * 40 + '\n')
        for key, value in metrics.items():
            f.write('%-12s: %.4f\n' % (key, value))
        f.write('-' * 40 + '\n')
        f.write('Precision/Recall/F1: IoU=0.5, all areas, maxDets=%d. Recall is the final COCO recall;\n'
                % info.get('max_detections', 100))
        f.write('Precision is the mean interpolated precision over the recall thresholds below it.\n')
    return txt_path


def evaluate_checkpoint(model_path, dataset, kernel_size, dilation, *, mode=0,
                        model_class=None, model_kwargs=None):
    model_path = os.path.abspath(model_path)
    cocoGt_path, dataset_img_path = DATASETS[dataset]
    if model_class is None:
        model_class, _ = DATASET_MODELS[dataset]
        for folder in Path(model_path).parents:
            ablation = re.search(r'-module-swarm(0|1)-cdf(0|1)$', folder.name)
            if ablation:
                from nets.python5_11_module_ablation import ABLATION_MODELS

                model_class = ABLATION_MODELS[dataset]
                model_kwargs = dict(zip(('swarm_enabled', 'cdf_enabled'), (v == '1' for v in ablation.groups())))
                break
    max_detections = DATASET_MAX_DETECTIONS.get(dataset, MAP_vid._defaults['max_detections'])
    print(f'Weights: {model_path}\nDataset: {dataset} | kernel_size={kernel_size} | dilation={dilation}'
          f' | max_detections={max_detections}')

    cocoGt      = COCO(cocoGt_path)

    ids         = cocoGt.getImgIds()
    category_ids = cocoGt.getCatIds()
    # Results go next to the weights.
    temp_save_path = os.path.dirname(model_path)
    yolo = None
    if mode in (0, 1):
        yolo = MAP_vid(model_path=model_path, kernel_size=kernel_size, dilation=dilation,
                       model_class=model_class, model_kwargs=model_kwargs or {},
                       max_detections=max_detections)
        results = []
        for image_id in tqdm(ids):
            image_path  = os.path.join(dataset_img_path, cocoGt.loadImgs(image_id)[0]['file_name'])

            images = get_history_imgs(image_path)
            images = [Image.open(item) for item in images]

            results     = yolo.detect_image(image_id, images, results, category_ids)
        with open(os.path.join(temp_save_path, 'eval_results.json'),"w") as f:
            json.dump(results, f)

    if mode in (0, 2):
        cocoDt      = cocoGt.loadRes(os.path.join(temp_save_path, 'eval_results.json'))
        cocoEval    = COCOeval(cocoGt, cocoDt, 'bbox')
        # The last entry is the one mAP50, mAP50:95 and the P/R/F1 below are reported at.
        cocoEval.params.maxDets = [1, 10, max_detections]
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()
        metrics, precision_50 = summarize_metrics(cocoEval)

        print("Precision: %.4f, Recall: %.4f, F1: %.4f, mAP50: %.4f" % (
            metrics['Precision'], metrics['Recall'], metrics['F1'], metrics['mAP50']))
        print("Get map done.")
        with open(os.path.join(temp_save_path, "pr_curve.txt"), 'w') as f:
            for pred in precision_50:
                f.writelines(str(pred)+'\t')

        info = {
            'weights'       : model_path,
            'network'       : model_class.__module__,
            'dataset'       : dataset,
            'annotations'   : cocoGt_path,
            'kernel_size'   : kernel_size,
            'dilation'      : dilation,
            'input_shape'   : MAP_vid._defaults['input_shape'],
            'confidence'    : MAP_vid._defaults['confidence'],
            'nms_iou'       : MAP_vid._defaults['nms_iou'],
            'max_detections': max_detections,
            'images'        : len(ids),
            'time'          : datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        }
        if model_kwargs:
            info.update(model_kwargs)
        txt_path = save_metrics(temp_save_path, os.path.basename(model_path), metrics, info)
        print('Metrics saved to ' + txt_path)


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(*resolve_run(args), mode=args.map_mode)
