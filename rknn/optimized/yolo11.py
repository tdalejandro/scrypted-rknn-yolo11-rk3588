# adapted from https://github.com/airockchip/rknn_model_zoo/blob/eaa94d6f57ca553d493bf3bd7399a070452d2774/examples/yolov6/python/yolov6.py

import numpy as np


OBJ_THRESH = 0.25
NMS_THRESH = 0.45

IMG_SIZE = (960, 544)  # (width, height), YOLO11n 16:9 static shape

# The detection heads run at strides 8/16/32, so both dimensions must be
# multiples of 32 for the grid/stride math below to be exact.
assert IMG_SIZE[0] % 32 == 0 and IMG_SIZE[1] % 32 == 0, 'IMG_SIZE must be a multiple of 32'

# COCO class names as the rest of Scrypted spells them (common/coco.py), not the
# VOC-style ones from the rknn_model_zoo demo. Scrypted NVR only keeps detections
# whose name it knows, and its vehicle set has "motorcycle": as "motorbike" every
# motorcycle was dropped.
CLASSES = ("person", "bicycle", "car","motorcycle","airplane","bus ","train","truck ","boat","traffic light",
           "fire hydrant","stop sign ","parking meter","bench","bird","cat","dog ","horse ","sheep","cow","elephant",
           "bear","zebra ","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
           "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife ",
           "spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza ","donut","cake","chair","couch",
           "potted plant","bed","dining table","toilet ","tv","laptop	","mouse	","remote ","keyboard ","cell phone","microwave ",
           "oven ","toaster","sink","refrigerator ","book","clock","vase","scissors ","teddy bear ","hair drier", "toothbrush ")
CLASSES = [c.strip() for c in CLASSES]

coco_id_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
         35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
         64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def nms_boxes(boxes, scores):
    """Suppress non-maximal boxes.
    # Returns
        keep: ndarray, index of effective boxes.
    """
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def decode_boxes(position, idx, grid_h, grid_w):
    """Decode xyxy boxes for the selected cells of one branch.

    idx holds flat cell indices (row * grid_w + col). Only those cells go
    through the DFL softmax, which is the expensive part of the decode.
    """
    channels = position.shape[1]
    if channels == 4:
        dist = position.reshape(4, -1)[:, idx]
    else:
        # Distribution Focal Loss (DFL): expected value over the bins of each side
        bins = channels // 4
        p = position.reshape(4, bins, -1)[:, :, idx]
        p = np.exp(p - p.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        dist = (p * np.arange(bins, dtype=np.float32).reshape(1, bins, 1)).sum(axis=1)

    grid_y, grid_x = np.divmod(idx, grid_w)
    # YOLO strides are uniform (8/16/32) so both are equal per branch, but keep
    # the axes explicit so non-uniform shapes cannot silently mis-scale.
    stride_x, stride_y = IMG_SIZE[0]//grid_w, IMG_SIZE[1]//grid_h

    return np.stack((
        (grid_x + 0.5 - dist[0]) * stride_x,
        (grid_y + 0.5 - dist[1]) * stride_y,
        (grid_x + 0.5 + dist[2]) * stride_x,
        (grid_y + 0.5 + dist[3]) * stride_y), axis=1)

def post_process(input_data):
    """Threshold the class scores first, then decode only the surviving cells.

    The rknn_model_zoo code this was adapted from decodes every cell (10710 at
    960x544) and thresholds afterwards, which costs the same for an empty scene
    as for a busy one. Thresholding first returns the same detections
    (tests/test_post_process.py checks it against the reference implementation)
    and took the plugin's CPU time per detection, measured in production on an
    RK3588, from ~9.4 ms to ~1-2 ms. The test's own timing (~17 ms -> ~0.3-1.4 ms)
    overstates the absolute numbers when it runs on a little core.

    The score_sum output (if present) is not used as a pre-filter: it is
    quantized on its own scale, so it is not guaranteed to be >= the max class
    score of the cell and could drop boxes that sit right at OBJ_THRESH.
    """
    default_branch=3
    pair_per_branch = len(input_data)//default_branch
    boxes, classes, scores = [], [], []
    for i in range(default_branch):
        position = input_data[pair_per_branch*i]
        classes_conf = input_data[pair_per_branch*i+1]
        n, class_num, grid_h, grid_w = classes_conf.shape
        assert n == 1, 'post_process expects a batch of 1'

        classes_conf = classes_conf.reshape(class_num, -1)
        class_max_score = classes_conf.max(axis=0)
        idx = np.nonzero(class_max_score >= OBJ_THRESH)[0]
        if idx.size == 0:
            continue

        boxes.append(decode_boxes(position, idx, grid_h, grid_w))
        classes.append(classes_conf[:, idx].argmax(axis=0))
        scores.append(class_max_score[idx])

    if not boxes:
        return [], [], []

    boxes = np.concatenate(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    # nms
    nboxes, nclasses, nscores = [], [], []
    for class_id in set(classes):
        inds = np.where(classes == class_id)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]
        keep = nms_boxes(b, s)

        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(c[keep])
            nscores.append(s[keep])

    if not nclasses and not nscores:
        return [], [], []

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores
