import os
import json

import cv2
import numpy as np
import mmcv
from mmcv import ProgressBar

from mmdet.datasets.custom import CustomDataset
from mmdet.datasets.pipelines import Compose
from mmdet.datasets.builder import DATASETS
from mmdet.utils import get_root_logger
from shapely.geometry import Polygon, Point, LineString, MultiLineString, MultiPoint
from shapely.geometry.collection import GeometryCollection
import torch
from tools.ganet.tusimple.tusimple_evaluate import LaneEval
from projects.plugin.datasets.pipelines.lane_target_collect import *
from projects.plugin.datasets.pipelines.albumentation import *
#from .lane_metric import LaneF1Metric
@DATASETS.register_module()
class BDD100KDataset(CustomDataset):

    def __init__(self,
                 data_root,
                 torch_file,
                 pipeline,
                 test_mode=False,
                 work_dir=None,
                 split_folder="train",
                 **kwargs, # evalcore
                 ):
        self.img_prefix = data_root
        self.images_root = data_root + "/bdd100k/" + "images/" + "100k/" + split_folder
        self.test_mode = test_mode
        self.work_dir = work_dir
        self.data_root = data_root
        self.data_list = torch_file
        self.logger = get_root_logger(log_level='INFO')

        # read image list
        self.img_infos = self.parser_datalist(torch_file) # [dict_keys(['lanes', 'h_samples', 'raw_file']),...]
        # set group flag for the sampler
        if not self.test_mode: # test模式不设置group怎么办 todo
            self._set_group_flag()
        self.pipeline = Compose(pipeline) # 4, other transpose
        self.check_or_not = False
        self.LANE_CLS = {
            'single yellow': 0,
            'single white': 1,
            'crosswalk': 2,
            'double white': 3,
            'double other': 4,
            'road curb': 5,
            'single other': 6,
            'double yellow': 7
        }
    
    def set_all_scenes(self):
        pass
    
    def parser_datalist(self, torch_file):
        raw_data = torch.load(torch_file)
        img_infos = []
        for item in raw_data:
            # Crea un nuovo dizionario filtrato per ogni frame
            filtered_item = {
                'name': item.get('name'), 
                'attributes': item.get('attributes', {}),
                'lane_labels': item.get('lane_labels', [])
            }
            img_infos.append(filtered_item)
        print(img_infos[0])
            
        return img_infos
    
    def _set_group_flag(self):
        self.flag = np.zeros(len(self), dtype=np.uint8)
        for i in range(len(self)):
            self.flag[i] = 1

    def __len__(self):
        return len(self.img_infos)

    def prepare_train_img(self, idx):
        ori_filename = self.img_infos[idx]['name']
        filename = os.path.join(self.images_root, ori_filename)
        img = cv2.imread(filename)
        ori_shape = img.shape
        offset_x = 0
        offset_y = 0
        img_shape = img.shape
        kps, id_classes, id_instances = self.load_labels(idx, offset_x, offset_y)
        results = dict(filename=filename,
                       ori_filename=ori_filename,
                       img=img,
                       gt_points=kps,
                       gt_points_for_show=kps,
                       id_classes=id_classes,
                       id_instances=id_instances,
                       img_shape=img_shape,
                       ori_shape=ori_shape,
                       img_info=self.img_infos[idx],
                       offset_x = offset_x,
                       offset_y = offset_y
                  )
        results = self.pipeline(results)
        results['img'] = [results['img']] # 为了可视化方便
        results['img_metas'] = [results['img_metas']]
        return results
    
    def prepare_test_img(self, idx):
        return self.prepare_train_img(idx)

    def load_labels(self, idx, offset_x, offset_y):
        lanes = []
        id_classes = []
        id_instances = []
        for lane in self.img_infos[idx]['lane_labels']:
            flat_kps = []
            for kp in lane['keypoints']:
                flat_kps.append(float(kp[0]) + offset_x)
                flat_kps.append(float(kp[1]) + offset_y)
                
            lanes.append(flat_kps)
            id_classes.append(self.LANE_CLS[lane['attributes']['laneTypes']])
            id_instances.append(lane['id'])
        return lanes, id_classes, id_instances
    
    def format_results(self, outputs, **kwargs):
        save_file = self.work_dir + '/format/tusimple_format.json'
        if outputs==None:
            return save_file
        mmcv.mkdir_or_exist(os.path.dirname(save_file))
        f_pr = open(save_file,'w')
        bar = ProgressBar(len(outputs))
        for idx, output in enumerate(outputs):
            result, virtual_center, cluster_center = output['final_dict_list']
            pred = self.img_infos[idx] # 准备target的时候的info
            h_samples = pred['h_samples']
            tusimple_lanes = tusimple_convert_formal(
                result, h_samples, output['img_metas']['ori_shape'][1])
            tusimple_sample = dict(
                lanes=tusimple_lanes,
                h_samples=h_samples,
                raw_file=pred['raw_file'],
                run_time=20)
            json.dump(tusimple_sample, f_pr)
            f_pr.write('\n')
            bar.update()

        f_pr.close()
        print(f"\nwriting tusimple results to {save_file}")
        return save_file

    def evaluate(self, outputs, **eval_kwargs):
        """
        Valuta le predizioni del modello usando LaneF1Metric su GPU, 
        includendo le classi predette dal network.
        """
        # Estrai il tipo di matching da eval_kwargs, default a "polyline"
        metric_matching = eval_kwargs.get('metric_matching', 'polyline')

        # Identifica il device corrente (GPU se disponibile)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Recupera le dimensioni dell'immagine se serve il matching "mask"
        img_shape = (640, 320)
        
        # Inizializza la metrica e spostala sulla GPU
        metric = LaneF1Metric(
            thresholds_px=(5.0, 10.0, 20.0),
            thresholds_iou=(0.5, 0.75),
            matching=metric_matching,
            image_size=img_shape,
            dist_sync_on_step=False,
            sync_on_compute=False   
        ).to(device)

        self.logger.info(f"Iniziando la valutazione con LaneF1Metric ({metric_matching}) su {device}...")
        
        for idx, output in enumerate(outputs):
            # ==========================================
            # 1. PREPARAZIONE GROUND TRUTH
            # ==========================================
            lanes_gt, classes_gt, id_instances = self.load_labels(idx, 0, 0)
            gt_formatted = []
            img_meta = output['img_metas']
            
            ori_scale = (1280, 720)
            img_scale = (640, 360)
            crop_bbox = [0, 20, 640, 340]
            
            # Calcoliamo di quanto il Resize ha rimpicciolito l'immagine (0.5 in entrambi gli assi)
            ratio_x = img_scale[0] / ori_scale[0]  
            ratio_y = img_scale[1] / ori_scale[1]  
            
            for lane, cls in zip(lanes_gt, classes_gt):
                if len(lane) < 4: continue
                
                pts = torch.tensor(lane, dtype=torch.float32, device=device).view(-1, 2)
                
                # 1. Scaliamo i punti GT alla dimensione post-resize (640x360)
                pts[:, 0] *= ratio_x
                pts[:, 1] *= ratio_y
                
                # 2. Filtriamo i punti che cadono fuori dal Crop Bounding Box.
                # Se cadono a Y < 20 o Y > 340, il network non li ha visti durante il train!
                valid_mask = (pts[:, 0] >= crop_bbox[0]) & (pts[:, 0] <= crop_bbox[2]) & \
                             (pts[:, 1] >= crop_bbox[1]) & (pts[:, 1] <= crop_bbox[3])
                
                pts = pts[valid_mask]
                
                # Aggiungiamo la linea solo se sopravvivono abbastanza punti validi nel crop
                if pts.shape[0] >= 2:
                    final_cls = int(cls)
                    gt_formatted.append({
                        "points": pts, 
                        "class": final_cls, 
                    })

            # ==========================================
            # 2. PREPARAZIONE PREDITTIONI
            # ==========================================
            # Unpack del post-processor modificato (ora contiene anche class_ids)
            result, virtual_center, class_ids, cluster_center = output['final_dict_list']
            pred_formatted = []
            
            # Itera simultaneamente sulle lane predetta e sulla sua classe assegnata dal grouping
            for p_lane, cls in zip(result, class_ids):
                # p_lane è una lista di tuple: [(x1,y1), (x2,y2), ...]
                pts = torch.tensor(p_lane, dtype=torch.float32, device=device).view(-1, 2)
                
                if pts.shape[0] >= 2: # Minimo 2 punti per formare una polyline
                    pred_formatted.append({"points": pts, "class": cls})

            # ==========================================
            # 3. AGGIORNAMENTO METRICA
            # ==========================================
            metric.update([pred_formatted], [gt_formatted])

        # ==========================================
        # 4. CALCOLO RISULTATI FINALI
        # ==========================================
        metric_results = metric.compute()
        metric.reset()

        # Converte i tensori di PyTorch in float/scalari per il logger di MMDetection
        eval_results = {}
        for k, v in metric_results.items():
            if torch.is_tensor(v):
                val = v.item()
                # Se è un NaN gestiamo con 0.0
                eval_results[k] = 0.0 if np.isnan(val) else val
            else:
                eval_results[k] = v
        if 'f1_10' in eval_results:
            eval_results['F1'] = eval_results['f1_10']
        elif 'f1_0.5' in eval_results: # nel caso tu usi le mask (IoU) invece che px
            eval_results['F1'] = eval_results['f1_0.5']
        else:
            eval_results['F1'] = 0.0
        
        for k, v in eval_results.items():
            self.logger.info(f"{k}: {v:.4f}")

        return eval_results
    
    def open_check(self):
        self.check_or_not=True
    
    def check_one_img(self,lanes):
        znum = 0
        for i,lane1 in enumerate(lanes):
            if len(lane1)<2:
                continue
            lane1 = LineString(lane1)
            for lane2 in lanes[i+1:]:
                if len(lane2)<2:
                    continue
                lane2 = LineString(lane2)
                ps = lane1.intersection(lane2)
                if not ps.is_empty:
                    if isinstance(ps,Point):
                        continue
                    elif isinstance(ps,MultiPoint):
                        znum += len(ps.geoms)
                    elif isinstance(ps,LineString):
                        znum += 1
                    elif isinstance(ps,MultiLineString):
                        znum += len(ps.geoms)
                    elif isinstance(ps,GeometryCollection):
                        znum += 1
                    else:
                        znum += 1
                        print(type(ps))
        return znum
        
    def check(self, pr_file): # outputs是一个一个图
        znum = 0
        znum_img = 0
        demo = []
        items = mmcv.list_from_file(pr_file)
        for item in items:
            pred = json.loads(item)
            path = os.path.join(self.data_root,pred['raw_file'])
            lanes = [[(x,y) for (x,y) in zip(lane,pred['h_samples']) if x>0] for lane in pred['lanes']]
            ret = self.check_one_img(lanes)
            if ret>0:
                znum+=ret
                znum_img+=1
                demo.append(path)
        ret_demo = demo if len(demo)>0 else ''
        return dict(
            znum = znum,
            znum_img = znum_img,
            demo = ret_demo,
            z_ratio = znum_img / len(items)
        )
        
def tusimple_convert_formal(lanes, h_samples, im_width, reg_x=-2):
    lane_samples = []
    for lane in lanes:
        lane_sample = []
        for h in h_samples:
            x = get_line_intersection(h, lane, im_width, reg_x)
            lane_sample.append(x)
        lane_samples.append(lane_sample)
    return lane_samples

def get_line_intersection(y, line, im_width, reg_x=-2):

    def in_line_range(val, start, end):
        s = min(start, end)
        e = max(start, end)
        if s <= val <= e and s != e:
            return True
        else:
            return False

    # reg_x = -2
    for i in range(len(line) - 1):
        point_start, point_end = line[i], line[i + 1]
        if in_line_range(y, point_start[1], point_end[1]):
            k = (point_end[0] - point_start[0]) / (point_end[1] - point_start[1])
            reg_x = int(k * (y - point_start[1]) + point_start[0] + 0.49999)
            break ## todo

    return reg_x

# /data2/hrz/datasets/tusimple/clips/0530/1492626760788443246_0/20.jpg

if __name__ == "__main__":
    data_root = "/home/michelem/GANet/"
    torch_file = "/home/michelem/GANet/val_gt.pt"
    train_compose = dict(bboxes=False, keypoints=True, masks=False)
    crop_bbox = [0, 160, 1280, 720]
    img_scale = (800, 320)


    train_al_pipeline = [
        dict(type='Compose', params=train_compose),
        dict(
            type='Crop',
            x_min=crop_bbox[0],
            x_max=crop_bbox[2],
            y_min=crop_bbox[1],
            y_max=crop_bbox[3],
            p=1),
        dict(type='HorizontalFlip', p=0.5),
        dict(type='Resize', height=img_scale[1], width=img_scale[0], p=1),
        dict(
            type='OneOf',
            transforms=[
                dict(
                    type='RGBShift',
                    r_shift_limit=10,
                    g_shift_limit=10,
                    b_shift_limit=10,
                    p=1.0),
                dict(
                    type='HueSaturationValue',
                    hue_shift_limit=(-10, 10),
                    sat_shift_limit=(-15, 15),
                    val_shift_limit=(-10, 10),
                    p=1.0),
            ],
            p=0.7),
        dict(type='JpegCompression', quality_lower=85, quality_upper=95, p=0.2),
        dict(
            type='OneOf',
            transforms=[
                dict(type='Blur', blur_limit=3, p=1.0),
                dict(type='MedianBlur', blur_limit=3, p=1.0)
            ],
            p=0.2),
        dict(type='RandomBrightness', limit=0.2, p=0.6),
        dict(
            type='ShiftScaleRotate',
            shift_limit=0.1,
            scale_limit=(-0.2, 0.2),
            rotate_limit=10,
            border_mode=0,
            p=0.6),
        dict(
            type='RandomResizedCrop',
            height=img_scale[1],
            width=img_scale[0],
            scale=(0.8, 1.2),
            ratio=(1.7, 2.7),
            p=0.6),
        dict(type='Resize', height=img_scale[1], width=img_scale[0], p=1),
    ]
    img_norm_cfg = dict(
    mean=[75.3, 76.6, 77.6], std=[50.5, 53.8, 54.3], to_rgb=False)
    max_lane_num = 6
    gaussian_hyper= dict(
        radius=2,
        root_radius=4,
    )
    hm_idx=0
    fpn_in_channels = [128, 256, 512]
    fpn_out_dim = 64
    attn_out_dim = 64
    fpn_attn_idx = -1
    fpn_down_scale = [8,16,32]
    sample_gt_points = [41, 21, 11] # 设置gt的数量
    sample_per_lane = [41, 21, 11] # 每条lane todo
    dcn_point_num = [7, 5, 3]
    deconv_layer = [True, False, False]            
    fpn_layer_num = len(fpn_down_scale)
    hm_down_scale = fpn_down_scale[hm_idx]    
    deconv_before = False        
    dis_weights = [1, 0.4, 0.2]
     
    CollectLanePoints = dict(
        type='CollectLanePoints',
        keys=['img', 'targets'],
        max_lane_num = max_lane_num,
        lane_extend = False,
        gaussian_hyper=gaussian_hyper,
        fpn_cfg=dict(
            hm_idx=hm_idx,
            fpn_down_scale=fpn_down_scale,
            sample_per_lane=sample_per_lane,
            deconv_layer=deconv_layer,
        ),
        dis_weights=dis_weights
    )
    val_pipeline = [
        # dict(type='albumentation', pipelines=train_al_pipeline),
        dict(type='Normalize', **img_norm_cfg),
        dict(type='DefaultFormatBundle'),
        CollectLanePoints,
    ]
    dataset = BDD100KDataset(data_root=data_root, torch_file=torch_file, pipeline=val_pipeline, test_mode=False, split_folder="val")
    dataset.parser_datalist(torch_file)
    dataset.prepare_train_img(0)