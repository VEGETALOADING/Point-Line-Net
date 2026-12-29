import os
import json

import torch
from tqdm import tqdm
import numpy as np

import transforms
from backbone import resnet50_fpn_backbone
from network_files import PointRCNN
from my_dataset_voc import VOCInstances
from train_utils import EvalCOCOMetric

def box_area(boxes):
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

def summarize(self, catId=None):
    """
    Compute and display summary metrics for evaluation results.
    Note this function can *only* be applied on the default parameter setting
    """

    def _summarize(ap=1, iouThr=None, areaRng='all', maxDets=100):
        p = self.params
        iStr = ' {:<18} {} @[ IoU={:<9} | area={:>6s} | maxDets={:>3d} ] = {:0.3f}'
        titleStr = 'Average Precision' if ap == 1 else 'Average Recall'
        typeStr = '(AP)' if ap == 1 else '(AR)'
        iouStr = '{:0.2f}:{:0.2f}'.format(p.iouThrs[0], p.iouThrs[-1]) \
            if iouThr is None else '{:0.2f}'.format(iouThr)

        aind = [i for i, aRng in enumerate(p.areaRngLbl) if aRng == areaRng]
        mind = [i for i, mDet in enumerate(p.maxDets) if mDet == maxDets]

        if ap == 1:
            # dimension of precision: [TxRxKxAxM]
            s = self.eval['precision']
            # IoU
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]

            if isinstance(catId, int):
                s = s[:, :, catId, aind, mind]
            else:
                s = s[:, :, :, aind, mind]

        else:
            # dimension of recall: [TxKxAxM]
            s = self.eval['recall']
            if iouThr is not None:
                t = np.where(iouThr == p.iouThrs)[0]
                s = s[t]

            if isinstance(catId, int):
                s = s[:, catId, aind, mind]
            else:
                s = s[:, :, aind, mind]

        if len(s[s > -1]) == 0:
            mean_s = -1
        else:
            mean_s = np.mean(s[s > -1])

        print_string = iStr.format(titleStr, typeStr, iouStr, areaRng, maxDets, mean_s)
        return mean_s, print_string

    stats, print_list = [0] * 12, [""] * 12
    stats[0], print_list[0] = _summarize(1)
    stats[1], print_list[1] = _summarize(1, iouThr=.5, maxDets=self.params.maxDets[2])
    stats[2], print_list[2] = _summarize(1, iouThr=.75, maxDets=self.params.maxDets[2])
    stats[3], print_list[3] = _summarize(1, areaRng='small', maxDets=self.params.maxDets[2])
    stats[4], print_list[4] = _summarize(1, areaRng='medium', maxDets=self.params.maxDets[2])
    stats[5], print_list[5] = _summarize(1, areaRng='large', maxDets=self.params.maxDets[2])
    stats[6], print_list[6] = _summarize(0, maxDets=self.params.maxDets[0])
    stats[7], print_list[7] = _summarize(0, maxDets=self.params.maxDets[1])
    stats[8], print_list[8] = _summarize(0, maxDets=self.params.maxDets[2])
    stats[9], print_list[9] = _summarize(0, areaRng='small', maxDets=self.params.maxDets[2])
    stats[10], print_list[10] = _summarize(0, areaRng='medium', maxDets=self.params.maxDets[2])
    stats[11], print_list[11] = _summarize(0, areaRng='large', maxDets=self.params.maxDets[2])

    print_info = "\n".join(print_list)

    if not self.eval:
        raise Exception('Please run accumulate() first')

    return stats, print_info

def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    #  When the shapes do not match,
    #  the shape of the returned output tensor follows the broadcasting rules
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # left-top [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # right-bottom [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    iou = inter / (area1[:, None] + area2 - inter)
    return iou

def matchPredictToGtbox(predict_boxes, gt_boxes, gt_linepoints):
    if gt_boxes.numel() == 0:
        device = predict_boxes.device
        linepoints = torch.zeros(
            (predict_boxes.shape), dtype=torch.int64, device=device
        )
    else:
        match_quality_matrix = box_iou(gt_boxes, predict_boxes)
        matched_vals, matches = match_quality_matrix.max(dim=0)
        linepoints = gt_linepoints[matches]

        return linepoints

def save_info(coco_evaluator, category_index: dict, distance, save_name: str = "record_mAP.txt"):
    iou_type = coco_evaluator.params.iouType
    print(f"IoU metric: {iou_type}")
    # calculate COCO info for all classes
    coco_stats, print_coco = summarize(coco_evaluator)

    # calculate voc info for every classes(IoU=0.5)
    classes = [v for v in category_index.values() if v != "N/A"]
    voc_map_info_list = []
    for i in range(len(classes)):
        stats, _ = summarize(coco_evaluator, catId=i)
        voc_map_info_list.append(" {:15}: {}".format(classes[i], stats[1]))

        # Print Precision and Recall for each category at IoU=0.5
        precision = coco_evaluator.eval['precision'][:, :, i, 0, 0]  # IoU=0.5
        recall = coco_evaluator.eval['recall'][:, i, 0, 0]  # IoU=0.5
        print(f"Category {classes[i]} - Precision: {np.mean(precision):.3f}, Recall: {np.mean(recall):.3f}")

    print_voc = "\n".join(voc_map_info_list)
    print(print_voc)

    # 将验证结果保存至txt文件中
    with open(save_name, "w") as f:
        record_lines = ["COCO results:",
                        print_coco,
                        "",
                        "mAP(IoU=0.5) for each category:",
                        print_voc]
        f.write("\n".join(record_lines))
        f.write("distance: {}".format(distance))

def distance(x0, y0, x1, y1, x2, y2):
    k = -((x1 - x0) * (x2 - x1) + (y1 - y0) * (y2 - y1)) / \
        ((x2 - x1) ** 2 + (y2 - y1) ** 2) * 1.0

    x_foot = k * (x2 - x1) + x1
    y_foot = k * (y2 - y1) + y1

    pos_on = ((x_foot - x1) > 0) ^ ((x_foot - x2) > 0)
    pos_not_on = ~ pos_on

    dist = torch.zeros_like(x0)

    dist[pos_on] = torch.norm(torch.stack((x_foot[pos_on] - x0[pos_on], y_foot[pos_on] - y0[pos_on]), dim=0),
                              p=2,
                              dim=0,
                              keepdim=False)

    a = torch.norm(torch.stack((x1[pos_not_on] - x0[pos_not_on], y1[pos_not_on] - y0[pos_not_on]), dim=0),
               p=2,
               dim=0,
               keepdim=False)
    b = torch.norm(torch.stack((x2[pos_not_on] - x0[pos_not_on], y2[pos_not_on] - y0[pos_not_on]), dim=0),
               p=2,
               dim=0,
               keepdim=False)
    dist[pos_not_on] = torch.where(a < b, a, b)

    return torch.mean(torch.min(dist.view(10, -1), dim=1).values)

def calculate_distance(predict_keyPoints, gt_keyPoints):

    predict_keyPoints = predict_keyPoints[..., :-1]
    mean_distance_in_image = 0
    for predict_instance, gt_instance in zip(predict_keyPoints, gt_keyPoints):

        gt_instance = gt_instance[(gt_instance[:, 0] != 0) & (gt_instance[:, 1] != 0)]

        gt_instance = torch.cat([
            gt_instance[0].view(1, 2),
            gt_instance[1:-1, :].repeat(1, 2).view(-1, 2),
            gt_instance[-1].view(1, 2)
        ]).view(-1, 4).repeat(10, 1).view(-1, 4)

        predict_instance = predict_instance.repeat(1, int(gt_instance.shape[0] / 10)).view(-1, 2)
        mean_distance_in_instance = distance(predict_instance[:, 0],
                 predict_instance[:, 1],
                 gt_instance[:, 0],
                 gt_instance[:, 1],
                 gt_instance[:, 2],
                 gt_instance[:, 3]).item()
        mean_distance_in_image += mean_distance_in_instance

    mean_distance_in_image /= predict_keyPoints.shape[0]
    return mean_distance_in_image

def main(parser_data):
    box_thresh = 0.1
    device = torch.device(parser_data.device if torch.cuda.is_available() else "cpu")
    print("Using {} device training.".format(device.type))

    data_transform = {
        "val": transforms.Compose([transforms.ToTensor()])
    }

    # read class_indict
    label_json_path = parser_data.label_json_path
    assert os.path.exists(label_json_path), "json file {} dose not exist.".format(label_json_path)
    with open(label_json_path, 'r') as f:
        category_index = json.load(f)

    data_root = parser_data.data_path

    # 注意这里的collate_fn是自定义的，因为读取的数据包括image和targets，不能直接使用默认的方法合成batch
    batch_size = parser_data.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using %g dataloader workers' % nw)

    # load validation data set
    val_dataset = VOCInstances(data_root, year="2012", txt_name="val.txt",
                               transforms=data_transform["val"], mode='val')
    val_dataset_loader = torch.utils.data.DataLoader(val_dataset,
                                                     batch_size=batch_size,
                                                     shuffle=False,
                                                     pin_memory=True,
                                                     num_workers=nw,
                                                     collate_fn=val_dataset.collate_fn)

    # create model
    backbone = resnet50_fpn_backbone(pretrain_path="resnet50.pth", trainable_layers=5)
    model = PointRCNN(backbone, num_classes=3)

    # 载入你自己训练好的模型权重
    weights_path = parser_data.weights_path
    assert os.path.exists(weights_path), "not found {} file.".format(weights_path)
    model.load_state_dict(torch.load(weights_path, map_location='cpu')['model'])

    model.to(device)

    # evaluate on the val dataset
    cpu_device = torch.device("cpu")

    det_metric = EvalCOCOMetric(val_dataset.coco, "bbox", "det_results.json")
    model.eval()
    distance = 0
    with torch.no_grad():
        for image, targets in tqdm(val_dataset_loader, desc="validation..."):
            # 将图片传入指定设备device
            image = list(img.to(device) for img in image)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # inference
            outputs = model(image)

            outputs = [{k: v.to(cpu_device) for k, v in t.items()} for t in outputs]

            batch_distance = 0
            for output, target in zip(outputs, targets):
                gt_boxes = target["ori_boxes"]
                gt_linepoints = target["ori_linepoints"]

                predict_keyPoints = output['keypoints']
                predict_scores = output["scores"]
                predict_boxes = output["boxes"]

                idxs = np.greater(predict_scores, box_thresh)
                idxs = idxs.bool()
                predict_keyPoints = predict_keyPoints[idxs].to(device)
                predict_boxes = predict_boxes[idxs].to(device)

                matched_GtLinepoints = matchPredictToGtbox(predict_boxes, gt_boxes, gt_linepoints)

                batch_distance += calculate_distance(predict_keyPoints, matched_GtLinepoints)
            distance += batch_distance / len(outputs)
            det_metric.update(targets, outputs)

    distance /= len(val_dataset_loader)
    det_metric.synchronize_results()
    det_metric.evaluate()

    save_info(det_metric.coco_evaluator, category_index, distance, "det_record_mAP.txt")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)

    # 使用设备类型
    parser.add_argument('--device', default='cuda', help='device')

    # 检测目标类别数(不包含背景)
    parser.add_argument('--num-classes', type=int, default=2, help='number of classes')

    # 数据集的根目录
    parser.add_argument('--data-path', default='/public/home/liubingwen/networks/object_detection/datasets/div4/VOCdevkit', help='dataset root')

    # 训练好的权重文件
    parser.add_argument('--weights-path', default='./save_weights/model_22.pth', type=str, help='training weights')

    # batch size(set to 1, don't change)
    parser.add_argument('--batch-size', default=1, type=int, metavar='N', help='batch size when validation.')

    # 类别索引和类别名称对应关系
    parser.add_argument('--label-json-path', type=str, default="./my_voc_indices.json")

    args = parser.parse_args()

    main(args)
