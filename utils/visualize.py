import os
import cv2
import json
import numpy as np

# 投影后的像素坐标上限：预测位姿发散时 x/z 可能到 1e20，转 int32 会溢出成 INT_MIN，
# 进而让下边的 sqrt/加法报 "invalid value"/"overflow" 警告（并把虚线循环拖死）。
MAX_ABS_PIXEL = 20000.0
MAX_ABS_T_M = 1000.0   # 平移超过 1 km 就认为预测发散，直接跳过绘图


def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_length=10, gap_length=8, line_type=cv2.LINE_AA):
    """绘制虚线（坐标先转 float64 并做有限性/长度检查）"""
    p1 = np.asarray(pt1, dtype=np.float64)
    p2 = np.asarray(pt2, dtype=np.float64)
    if not (np.isfinite(p1).all() and np.isfinite(p2).all()):
        return
    dist = float(np.hypot(*(p2 - p1)))
    if not np.isfinite(dist) or dist < 1e-6 or dist > MAX_ABS_PIXEL:
        return

    direction = (p2 - p1) / dist
    total_length = 0
    
    while total_length < dist:
        end_length = min(total_length + dash_length, dist)
        start_pt = (int(pt1[0] + direction[0] * total_length), 
                    int(pt1[1] + direction[1] * total_length))
        end_pt = (int(pt1[0] + direction[0] * end_length), 
                  int(pt1[1] + direction[1] * end_length))
        
        cv2.line(img, start_pt, end_pt, color, thickness, line_type)
        total_length += dash_length + gap_length
        
def plot_3dbbox(cfg, batch, output, img_path, is_plot_gt=True, is_plot_pred=True, is_plot_pred_compared=True):
    # 预测发散时（非有限 / |t| > 1 km）直接跳过：否则投影 x/z 会到 1e20，转 int32 溢出成 INT_MIN，
    # 后续 sqrt / 虚线循环会报 "invalid value"/"overflow" warning，而且白写一堆垃圾图。
    if "pred_t" in output:
        pred_t_all = np.asarray(output["pred_t"].detach().float().cpu(), dtype=np.float64)
        if not np.isfinite(pred_t_all).all() or np.abs(pred_t_all).max() > MAX_ABS_T_M:
            return
    with open(cfg.dataset.camera_json_path, 'r') as f:
        cam_data = json.load(f)
    cam_K = np.array(cam_data['cameraMatrix'], dtype=np.float32)

    with open(cfg.dataset.bbox_json_path, 'r') as f:
            bbox_data = json.load(f)
    kps_3d = np.array(bbox_data, dtype=np.float32) / 1000.0 

    edges_3d = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5),
        (2, 4), (2, 6), (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7)
        ]
    edges_2d = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for idx in range(len(batch['rgb_path'])):
        rgb_path = batch['rgb_path'][idx]
        img_id = os.path.splitext(os.path.split(rgb_path)[1])[0]
        img = cv2.imread(rgb_path) # BGR, uint8, [0,255]
        if img is None:
            print(f"[plot_3dbbox] 跳过无法读取的图像: {rgb_path}")
            continue
        img = np.ascontiguousarray(img) # 保证连续内存

        img_gt = img.copy()
        img_pred = img.copy()
        img_both = img.copy()

        # GT 位姿
        gt_t = batch['t'][idx].detach().cpu().numpy().reshape(3, 1)
        gt_r = batch['r'][idx].detach().cpu().numpy().reshape(3, 3) # batch中rot是9D
        bbox_gt_cam = gt_r @ kps_3d.T + gt_t
        pts_gt_2d = cam_K @ bbox_gt_cam
        pts_gt_2d = pts_gt_2d[:2] / pts_gt_2d[2]
        pts_gt_2d = pts_gt_2d.T.astype(np.int32)

        # Pred 位姿
        pred_t = output["pred_t"][idx].detach().cpu().numpy().reshape(3, 1)
        pred_r = output["pred_r"][idx].detach().cpu().numpy()

        bbox_pred_cam = pred_r @ kps_3d.T + pred_t
        pts_pred_2d = cam_K @ bbox_pred_cam
        pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
        pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        # 坐标轴长度来自 cfg.dataset.axis_len（毫米），位姿和包围盒顶点是米。
        origin_3d = np.array([[0, 0, 0]], dtype=np.float32).T  # [3, 1]
        axis_length = float(cfg.dataset.axis_len) / 1000.0
        x_axis = np.array([[axis_length, 0, 0]], dtype=np.float32).T
        y_axis = np.array([[0, axis_length, 0]], dtype=np.float32).T
        z_axis = np.array([[0, 0, axis_length]], dtype=np.float32).T

        # 坐标轴投影（GT）
        axes_gt_cam = gt_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + gt_t
        axes_gt_img = cam_K @ axes_gt_cam
        axes_gt_img = axes_gt_img[:2] / axes_gt_img[2]
        axes_gt_img = axes_gt_img.T.astype(np.int32)

        # 坐标轴投影（Pred）
        axes_pred_cam = pred_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        axes_pred_img = cam_K @ axes_pred_cam
        axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        axes_pred_img = axes_pred_img.T.astype(np.int32)
    
        # === 绘制 GT 图：绿色虚线表示真值 ===
        if is_plot_gt:
            gt_path = os.path.join(img_path, 'gt')
            os.makedirs(gt_path, exist_ok=True)
            for i, j in edges_3d:
                draw_dashed_line(img_gt, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            # for i, j in edges_2d:
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)  # X-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)  # Y-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)  # Z-axis
            cv2.imwrite(os.path.join(gt_path, f'{img_id}_gt.png'), img_gt)

        # === 绘制 Pred 图：红色实线表示预测结果 ===
        if is_plot_pred:
            pred_path = os.path.join(img_path, 'pred')
            os.makedirs(pred_path, exist_ok=True)
            for i, j in edges_3d:
                cv2.line(img_pred, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 2)
            # for i, j in edges_2d:
            #     cv2.line(img_pred, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 2)
            #     cv2.line(img_pred, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)
            cv2.imwrite(os.path.join(pred_path, f'{img_id}_pred.png'), img_pred)

        # === 绘制 Both 图：GT 用绿色虚线2宽，Pred 用红色实线1宽 ===
        for i, j in edges_3d:
            draw_dashed_line(img_both, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            cv2.line(img_both, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 1)
        # for i, j in edges_2d:
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
        #     cv2.line(img_both, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 1)
        #     cv2.line(img_both, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 1)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255,0,  0), 1)
        cv2.imwrite(os.path.join(img_path, f'{img_id}_bo.png'), img_both)

        # if is_plot_pred_compared:
        #     comp_path = os.path.join(img_path, 'compare')
        #     os.makedirs(comp_path, exist_ok=True)
        #     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        #     pred_r_list = [
        #         output["pred_r_origin"][idx].detach().cpu().numpy(),
        #         output["pred_r_reduced"][idx].detach().cpu().numpy(),
        #         output["pred_r"][idx].detach().cpu().numpy()
        #     ]
        #     titles = ['Pred Origin', 'Pred Reduced', 'Pred Final']

        #     for ax_idx, R_pred in enumerate(pred_r_list):
        #         img_compare = img.copy()
        #         bbox_pred_cam = R_pred @ kps_3d.T + pred_t
        #         pts_pred_2d = cam_K @ bbox_pred_cam
        #         pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
        #         pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        #         axes_pred_cam = R_pred @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        #         axes_pred_img = cam_K @ axes_pred_cam
        #         axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        #         axes_pred_img = axes_pred_img.T.astype(np.int32)

        #         # 绘制 3D bbox
        #         for i0, j0 in edges_3d:
        #             cv2.line(img_compare, tuple(pts_pred_2d[i0]), tuple(pts_pred_2d[j0]), (0, 255, 0), 2)
        #         for i0, j0 in edges_2d:
        #             cv2.line(img_compare, tuple(pts_pred_2d[8 + i0]), tuple(pts_pred_2d[8 + j0]), (0, 255, 0), 2)
        #             cv2.line(img_compare, tuple(pts_pred_2d[12 + i0]), tuple(pts_pred_2d[12 + j0]), (0, 255, 0), 2)

        #         # 绘制坐标轴
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)

        #         # 转为 RGB 显示 matplotlib
        #         img_compare = cv2.cvtColor(img_compare, cv2.COLOR_BGR2RGB)

        #         axes[ax_idx].imshow(img_compare)
        #         axes[ax_idx].set_title(titles[ax_idx])
        #         axes[ax_idx].axis('off')

        #     plt.tight_layout()
        #     img_comp_path = os.path.join(comp_path, f'{img_id}_compare.png')
        #     plt.savefig(img_comp_path)
        #     plt.close()

def plot_3dbbox_swisscube(cfg, batch, output, img_path, is_plot_gt=True, is_plot_pred=True, is_plot_pred_compared=True):
    with open(cfg.dataset.camera_json_path, 'r') as f:
        cam_data = json.load(f)
    cam_K = np.array(cam_data['cameraMatrix'], dtype=np.float32)

    # SPEED+ 等数据集没有 8 顶点 bbox 文件，此时只绘制坐标轴。
    kps_3d = None
    bbox_json_path = getattr(cfg.dataset, 'bbox_json_path', '')
    if bbox_json_path and os.path.isfile(bbox_json_path):
        with open(bbox_json_path, 'r') as f:
            bbox_data = json.load(f)
        # 兼容 [8, 3] 与 [[8, 3]]（如 swisscube_bbox.json）两种写法
        kps_3d = np.asarray(bbox_data, dtype=np.float32).reshape(-1, 3) / 1000.0

    edges_3d = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5),
        (2, 4), (2, 6), (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7)
        ]
    edges_2d = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for idx in range(len(batch['rgb_path'])):
        rgb_path = batch['rgb_path'][idx]
        # BOP 数据集（如 SwissCube）各序列的图像文件名重复，用路径尾部拼出唯一名字
        img_id = '_'.join(os.path.splitext(rgb_path)[0].split(os.sep)[-4:])
        img = cv2.imread(rgb_path) # BGR, uint8, [0,255]
        img = np.ascontiguousarray(img) # 保证连续内存

        img_gt = img.copy()
        img_pred = img.copy()
        img_both = img.copy()

        # GT 位姿
        gt_t = batch['t'][idx].detach().cpu().numpy().reshape(3, 1)
        gt_r = batch['r'][idx].detach().cpu().numpy().reshape(3, 3) # batch中rot是9D

        # Pred 位姿
        pred_t = output["pred_t"][idx].detach().cpu().numpy().reshape(3, 1)
        pred_r = output["pred_r"][idx].detach().cpu().numpy()

        if kps_3d is not None:
            bbox_gt_cam = gt_r @ kps_3d.T + gt_t
            pts_gt_2d = cam_K @ bbox_gt_cam
            pts_gt_2d = pts_gt_2d[:2] / pts_gt_2d[2]
            pts_gt_2d = pts_gt_2d.T.astype(np.int32)

            bbox_pred_cam = pred_r @ kps_3d.T + pred_t
            pts_pred_2d = cam_K @ bbox_pred_cam
            pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
            pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        # 坐标轴定义（单位：米）
        origin_3d = np.array([[0, 0, 0]], dtype=np.float32).T  # [3, 1]
        axis_length = 0.20  # 5 cm
        x_axis = np.array([[axis_length, 0, 0]], dtype=np.float32).T
        y_axis = np.array([[0, axis_length, 0]], dtype=np.float32).T
        z_axis = np.array([[0, 0, axis_length]], dtype=np.float32).T

        # 坐标轴投影（GT）
        axes_gt_cam = gt_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + gt_t
        axes_gt_img = cam_K @ axes_gt_cam
        axes_gt_img = axes_gt_img[:2] / axes_gt_img[2]
        axes_gt_img = axes_gt_img.T.astype(np.int32)

        # 坐标轴投影（Pred）
        axes_pred_cam = pred_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        axes_pred_img = cam_K @ axes_pred_cam
        axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        axes_pred_img = axes_pred_img.T.astype(np.int32)
    
        # === 绘制 GT 图：绿色虚线表示真值 ===
        if is_plot_gt:
            gt_path = os.path.join(img_path, 'gt')
            os.makedirs(gt_path, exist_ok=True)
            if kps_3d is not None:
                for i, j in edges_3d:
                    draw_dashed_line(img_gt, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            # for i, j in edges_2d:
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)  # X-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)  # Y-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)  # Z-axis
            cv2.imwrite(os.path.join(gt_path, f'{img_id}_gt.png'), img_gt)

        # === 绘制 Pred 图：红色实线表示预测结果 ===
        if is_plot_pred:
            pred_path = os.path.join(img_path, 'pred')
            os.makedirs(pred_path, exist_ok=True)
            if kps_3d is not None:
                for i, j in edges_3d:
                    cv2.line(img_pred, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 2)
            # for i, j in edges_2d:
            #     cv2.line(img_pred, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 2)
            #     cv2.line(img_pred, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)
            cv2.imwrite(os.path.join(pred_path, f'{img_id}_pred.png'), img_pred)

        # === 绘制 Both 图：GT 用红色虚线，Pred 用绿色实线 ===
        if kps_3d is not None:
            for i, j in edges_3d:
                draw_dashed_line(img_both, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
                cv2.line(img_both, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 1)
        # for i, j in edges_2d:
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
        #     cv2.line(img_both, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 1)
        #     cv2.line(img_both, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 1)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255,0,  0), 1)
        cv2.imwrite(os.path.join(img_path, f'{img_id}_bo.png'), img_both)

def plot_3dbbox_speedplus(cfg, batch, output, img_path, is_plot_gt=True, is_plot_pred=True, is_plot_pred_compared=True):
    with open(cfg.dataset.camera_json_path, 'r') as f:
        cam_data = json.load(f)
    cam_K = np.array(cam_data['cameraMatrix'], dtype=np.float32)

    # SPEED+ 等数据集没有 8 顶点 bbox 文件，此时只绘制坐标轴。
    kps_3d = None
    bbox_json_path = getattr(cfg.dataset, 'bbox_json_path', '')
    if bbox_json_path and os.path.isfile(bbox_json_path):
        with open(bbox_json_path, 'r') as f:
            bbox_data = json.load(f)
        kps_3d = np.array(bbox_data, dtype=np.float32) / 1000.0

    edges_3d = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5),
        (2, 4), (2, 6), (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7)
        ]
    edges_2d = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for idx in range(len(batch['rgb_path'])):
        rgb_path = batch['rgb_path'][idx]
        img_id = os.path.splitext(os.path.split(rgb_path)[1])[0]
        img = cv2.imread(rgb_path) # BGR, uint8, [0,255]
        img = np.ascontiguousarray(img) # 保证连续内存

        img_gt = img.copy()
        img_pred = img.copy()
        img_both = img.copy()

        # GT 位姿
        gt_t = batch['t'][idx].detach().cpu().numpy().reshape(3, 1)
        gt_r = batch['r'][idx].detach().cpu().numpy().reshape(3, 3) # batch中rot是9D

        # Pred 位姿
        pred_t = output["pred_t"][idx].detach().cpu().numpy().reshape(3, 1)
        pred_r = output["pred_r"][idx].detach().cpu().numpy()

        if kps_3d is not None:
            bbox_gt_cam = gt_r @ kps_3d.T + gt_t
            pts_gt_2d = cam_K @ bbox_gt_cam
            pts_gt_2d = pts_gt_2d[:2] / pts_gt_2d[2]
            pts_gt_2d = pts_gt_2d.T.astype(np.int32)

            bbox_pred_cam = pred_r @ kps_3d.T + pred_t
            pts_pred_2d = cam_K @ bbox_pred_cam
            pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
            pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        # 坐标轴定义（单位：米）
        origin_3d = np.array([[0, 0, 0]], dtype=np.float32).T  # [3, 1]
        axis_length = 0.20  # 5 cm
        x_axis = np.array([[axis_length, 0, 0]], dtype=np.float32).T
        y_axis = np.array([[0, axis_length, 0]], dtype=np.float32).T
        z_axis = np.array([[0, 0, axis_length]], dtype=np.float32).T

        # 坐标轴投影（GT）
        axes_gt_cam = gt_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + gt_t
        axes_gt_img = cam_K @ axes_gt_cam
        axes_gt_img = axes_gt_img[:2] / axes_gt_img[2]
        axes_gt_img = axes_gt_img.T.astype(np.int32)

        # 坐标轴投影（Pred）
        axes_pred_cam = pred_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        axes_pred_img = cam_K @ axes_pred_cam
        axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        axes_pred_img = axes_pred_img.T.astype(np.int32)
    
        # === 绘制 GT 图：绿色虚线表示真值 ===
        if is_plot_gt:
            gt_path = os.path.join(img_path, 'gt')
            os.makedirs(gt_path, exist_ok=True)
            if kps_3d is not None:
                for i, j in edges_3d:
                    draw_dashed_line(img_gt, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            # for i, j in edges_2d:
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
            #     draw_dashed_line(img_gt, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)  # X-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)  # Y-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)  # Z-axis
            cv2.imwrite(os.path.join(gt_path, f'{img_id}_gt.png'), img_gt)

        # === 绘制 Pred 图：红色实线表示预测结果 ===
        if is_plot_pred:
            pred_path = os.path.join(img_path, 'pred')
            os.makedirs(pred_path, exist_ok=True)
            if kps_3d is not None:
                for i, j in edges_3d:
                    cv2.line(img_pred, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 2)
            # for i, j in edges_2d:
            #     cv2.line(img_pred, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 2)
            #     cv2.line(img_pred, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)
            cv2.imwrite(os.path.join(pred_path, f'{img_id}_pred.png'), img_pred)

        # === 绘制 Both 图：GT 用红色虚线，Pred 用绿色实线 ===
        if kps_3d is not None:
            for i, j in edges_3d:
                draw_dashed_line(img_both, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
                cv2.line(img_both, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 1)
        # for i, j in edges_2d:
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
        #     cv2.line(img_both, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 1)
        #     cv2.line(img_both, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 1)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255,0,  0), 1)
        cv2.imwrite(os.path.join(img_path, f'{img_id}_bo.png'), img_both)

# === 对 pred_seq 做可视化 ===
def visualize_pred_seq(cfg, batch, pred_seq, seq_path, num_steps=6):
    """
    pred_seq: list of (pred_t, pred_r_6d) for each diffusion step
    num_steps: 从最后一步开始，每隔多少步选一张
    """
    b = len(batch["rgb_path"])
    total_steps = len(pred_seq)

    # 自定义选取 step 索引
    step_indices = [9, 14, 19, 24, 29, 34, 39, 41, 43, 45, 47, 48, 49]  # 也可以改成动态计算
    step_indices= np.arange(0, total_steps)
    # 读取相机和 3D bbox
    with open(cfg.dataset.camera_json_path, 'r') as f:
        cam_data = json.load(f)
    cam_K = np.array(cam_data['cameraMatrix'], dtype=np.float32)
    with open(cfg.dataset.bbox_json_path, 'r') as f:
        bbox_data = json.load(f)
    kps_3d = np.array(bbox_data, dtype=np.float32) / 1000.0
    edges_3d = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5),
        (2, 4), (2, 6), (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7)
    ]

    origin_3d = np.array([[0, 0, 0]], dtype=np.float32).T
    axis_length = float(cfg.dataset.axis_len) / 1000.0  # cfg 为毫米，位姿和包围盒顶点是米
    x_axis = np.array([[axis_length, 0, 0]], dtype=np.float32).T
    y_axis = np.array([[0, axis_length, 0]], dtype=np.float32).T
    z_axis = np.array([[0, 0, axis_length]], dtype=np.float32).T

    for idx in range(b):
        rgb_path = batch['rgb_path'][idx]
        img_id = os.path.splitext(os.path.split(rgb_path)[1])[0]
        img_orig = cv2.imread(rgb_path)
        img_orig = np.ascontiguousarray(img_orig)

        # GT 位姿
        gt_t = batch['t'][idx].cpu().numpy().reshape(3,1)
        gt_r = batch['r'][idx].cpu().numpy().reshape(3,3)

        for step_i in step_indices:
            pred_t_step, rotmat_step = pred_seq[step_i]
            pred_t_vec = pred_t_step[idx].cpu().numpy().reshape(3,1)
            rotmat_final_step = rotmat_step[idx].cpu().numpy()

            img_step = img_orig.copy()

            # --- 绘制 GT bbox + 坐标轴 (虚线) ---
            bbox_gt_cam = gt_r @ kps_3d.T + gt_t
            pts_gt_2d = cam_K @ bbox_gt_cam
            pts_gt_2d = (pts_gt_2d[:2] / pts_gt_2d[2]).T.astype(np.int32)

            axes_gt_cam = gt_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + gt_t
            axes_gt_img = cam_K @ axes_gt_cam
            axes_gt_img = (axes_gt_img[:2]/axes_gt_img[2]).T.astype(np.int32)

            for i, j in edges_3d:
                draw_dashed_line(img_step, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            draw_dashed_line(img_step, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)
            draw_dashed_line(img_step, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)
            draw_dashed_line(img_step, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)

            # --- 绘制 Pred bbox + 坐标轴 (实线) ---
            bbox_cam = rotmat_final_step @ kps_3d.T + pred_t_vec
            pts_2d = cam_K @ bbox_cam
            pts_2d = (pts_2d[:2] / pts_2d[2]).T.astype(np.int32)

            axes_cam = rotmat_final_step @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t_vec
            axes_img = cam_K @ axes_cam
            axes_img = (axes_img[:2]/axes_img[2]).T.astype(np.int32)

            for i, j in edges_3d:
                cv2.line(img_step, tuple(pts_2d[i]), tuple(pts_2d[j]), (0, 0, 255), 2)
            cv2.line(img_step, tuple(axes_img[0]), tuple(axes_img[1]), (0, 0, 255), 2)
            cv2.line(img_step, tuple(axes_img[0]), tuple(axes_img[2]), (0, 255, 0), 2)
            cv2.line(img_step, tuple(axes_img[0]), tuple(axes_img[3]), (255, 0, 0), 2)

            # 保存图片，后缀用真实 step 索引
            save_path = os.path.join(seq_path, f"{img_id}_step{step_i+1}.png")
            os.makedirs(seq_path, exist_ok=True)
            cv2.imwrite(save_path, img_step)

def plot_3dbbox_iter(cfg, batch, output, img_path, is_plot_gt=True, is_plot_pred=True, is_plot_pred_compared=True,
                filename=None, note=None):
    """把 GT（绿色虚线）与预测（红色实线）画到 RGB 图上。

    filename: 为 None 时 GT/预测对比图写 ``{img_id}_bo.png``；传入 str 或与
        ``batch['rgb_path']`` 等长的 list 时，改用给定文件名（如迭代过程用的
        ``{img_id}_step{step}.png``），不再写 ``_bo.png``。
    note: 可选 str 或与 batch 等长的 list，在对比图左上角写一行文字（如 step 序号）。
    """
    with open(cfg.dataset.camera_json_path, 'r') as f:
        cam_data = json.load(f)
    cam_K = np.array(cam_data['cameraMatrix'], dtype=np.float32)

    with open(cfg.dataset.bbox_json_path, 'r') as f:
            bbox_data = json.load(f)
    kps_3d = np.array(bbox_data, dtype=np.float32) / 1000.0 

    edges_3d = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5),
        (2, 4), (2, 6), (3, 5), (3, 6),
        (4, 7), (5, 7), (6, 7)
        ]
    edges_2d = [(0, 1), (1, 2), (2, 3), (3, 0)]

    for idx in range(len(batch['rgb_path'])):
        rgb_path = batch['rgb_path'][idx]
        img_id = os.path.splitext(os.path.split(rgb_path)[1])[0]
        img = cv2.imread(rgb_path) # BGR, uint8, [0,255]
        if img is None:
            print(f"[plot_3dbbox] 跳过无法读取的图像: {rgb_path}")
            continue
        img = np.ascontiguousarray(img) # 保证连续内存

        img_gt = img.copy()
        img_pred = img.copy()
        img_both = img.copy()

        # GT 位姿
        gt_t = batch['t'][idx].detach().cpu().numpy().reshape(3, 1)
        gt_r = batch['r'][idx].detach().cpu().numpy().reshape(3, 3) # batch中rot是9D
        bbox_gt_cam = gt_r @ kps_3d.T + gt_t
        pts_gt_2d = cam_K @ bbox_gt_cam
        pts_gt_2d = pts_gt_2d[:2] / pts_gt_2d[2]
        pts_gt_2d = pts_gt_2d.T.astype(np.int32)

        # Pred 位姿
        pred_t = output["pred_t"][idx].detach().cpu().numpy().reshape(3, 1)
        pred_r = output["pred_r"][idx].detach().cpu().numpy()

        bbox_pred_cam = pred_r @ kps_3d.T + pred_t
        pts_pred_2d = cam_K @ bbox_pred_cam
        pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
        pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        # 坐标轴长度来自 cfg.dataset.axis_len（毫米），位姿和包围盒顶点是米。
        origin_3d = np.array([[0, 0, 0]], dtype=np.float32).T  # [3, 1]
        axis_length = float(cfg.dataset.axis_len) / 1000.0
        x_axis = np.array([[axis_length, 0, 0]], dtype=np.float32).T
        y_axis = np.array([[0, axis_length, 0]], dtype=np.float32).T
        z_axis = np.array([[0, 0, axis_length]], dtype=np.float32).T

        # 坐标轴投影（GT）
        axes_gt_cam = gt_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + gt_t
        axes_gt_img = cam_K @ axes_gt_cam
        axes_gt_img = axes_gt_img[:2] / axes_gt_img[2]
        axes_gt_img = axes_gt_img.T.astype(np.int32)

        # 坐标轴投影（Pred）
        axes_pred_cam = pred_r @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        axes_pred_img = cam_K @ axes_pred_cam
        axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        axes_pred_img = axes_pred_img.T.astype(np.int32)
    
        # === 绘制 GT 图：绿色虚线表示真值 ===
        if is_plot_gt:
            gt_path = os.path.join(img_path, 'gt')
            os.makedirs(gt_path, exist_ok=True)
            for i, j in edges_3d:
                draw_dashed_line(img_gt, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            for i, j in edges_2d:
                draw_dashed_line(img_gt, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
                draw_dashed_line(img_gt, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)  # X-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)  # Y-axis
            draw_dashed_line(img_gt, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)  # Z-axis
            cv2.imwrite(os.path.join(gt_path, f'{img_id}_gt.png'), img_gt)

        # === 绘制 Pred 图：红色实线表示预测结果 ===
        if is_plot_pred:
            pred_path = os.path.join(img_path, 'pred')
            os.makedirs(pred_path, exist_ok=True)
            for i, j in edges_3d:
                cv2.line(img_pred, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 2)
            # for i, j in edges_2d:
            #     cv2.line(img_pred, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 2)
            #     cv2.line(img_pred, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
            cv2.line(img_pred, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)
            cv2.imwrite(os.path.join(pred_path, f'{img_id}_pred.png'), img_pred)

        # === 绘制 Both 图：GT 用绿色虚线2宽，Pred 用红色实线1宽 ===
        for i, j in edges_3d:
            draw_dashed_line(img_both, tuple(pts_gt_2d[i]), tuple(pts_gt_2d[j]), (0, 255, 0), 2)
            cv2.line(img_both, tuple(pts_pred_2d[i]), tuple(pts_pred_2d[j]), (0, 0, 255), 1)
        # for i, j in edges_2d:
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[8 + i]), tuple(pts_gt_2d[8 + j]), (0, 255, 0), 2)
        #     draw_dashed_line(img_both, tuple(pts_gt_2d[12 + i]), tuple(pts_gt_2d[12 + j]), (0, 255, 0), 2)
        #     cv2.line(img_both, tuple(pts_pred_2d[8 + i]), tuple(pts_pred_2d[8 + j]), (0, 0, 255), 1)
        #     cv2.line(img_both, tuple(pts_pred_2d[12 + i]), tuple(pts_pred_2d[12 + j]), (0, 0, 255), 1)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[1]), (0, 0, 255), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[2]), (0, 255, 0), 2)
        draw_dashed_line(img_both, tuple(axes_gt_img[0]), tuple(axes_gt_img[3]), (255, 0, 0), 2)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 1)
        cv2.line(img_both, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255,0,  0), 1)

        # 可选文字标注（如 step 序号 / DDIM timestep）
        if note is not None:
            text = note[idx] if isinstance(note, (list, tuple)) else note
            if text:
                cv2.putText(img_both, str(text), (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2, cv2.LINE_AA)

        if filename is None:
            both_path = os.path.join(img_path, f'{img_id}_bo.png')
        else:
            name = filename[idx] if isinstance(filename, (list, tuple)) else filename
            both_path = os.path.join(img_path, name)
        os.makedirs(os.path.dirname(both_path) or '.', exist_ok=True)
        cv2.imwrite(both_path, img_both)

        # if is_plot_pred_compared:
        #     comp_path = os.path.join(img_path, 'compare')
        #     os.makedirs(comp_path, exist_ok=True)
        #     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        #     pred_r_list = [
        #         output["pred_r_origin"][idx].detach().cpu().numpy(),
        #         output["pred_r_reduced"][idx].detach().cpu().numpy(),
        #         output["pred_r"][idx].detach().cpu().numpy()
        #     ]
        #     titles = ['Pred Origin', 'Pred Reduced', 'Pred Final']

        #     for ax_idx, R_pred in enumerate(pred_r_list):
        #         img_compare = img.copy()
        #         bbox_pred_cam = R_pred @ kps_3d.T + pred_t
        #         pts_pred_2d = cam_K @ bbox_pred_cam
        #         pts_pred_2d = pts_pred_2d[:2] / pts_pred_2d[2]
        #         pts_pred_2d = pts_pred_2d.T.astype(np.int32)

        #         axes_pred_cam = R_pred @ np.concatenate([origin_3d, x_axis, y_axis, z_axis], axis=1) + pred_t
        #         axes_pred_img = cam_K @ axes_pred_cam
        #         axes_pred_img = axes_pred_img[:2] / axes_pred_img[2]
        #         axes_pred_img = axes_pred_img.T.astype(np.int32)

        #         # 绘制 3D bbox
        #         for i0, j0 in edges_3d:
        #             cv2.line(img_compare, tuple(pts_pred_2d[i0]), tuple(pts_pred_2d[j0]), (0, 255, 0), 2)
        #         for i0, j0 in edges_2d:
        #             cv2.line(img_compare, tuple(pts_pred_2d[8 + i0]), tuple(pts_pred_2d[8 + j0]), (0, 255, 0), 2)
        #             cv2.line(img_compare, tuple(pts_pred_2d[12 + i0]), tuple(pts_pred_2d[12 + j0]), (0, 255, 0), 2)

        #         # 绘制坐标轴
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[1]), (0, 0, 255), 2)
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[2]), (0, 255, 0), 2)
        #         cv2.line(img_compare, tuple(axes_pred_img[0]), tuple(axes_pred_img[3]), (255, 0, 0), 2)

        #         # 转为 RGB 显示 matplotlib
        #         img_compare = cv2.cvtColor(img_compare, cv2.COLOR_BGR2RGB)

        #         axes[ax_idx].imshow(img_compare)
        #         axes[ax_idx].set_title(titles[ax_idx])
        #         axes[ax_idx].axis('off')

        #     plt.tight_layout()
        #     img_comp_path = os.path.join(comp_path, f'{img_id}_compare.png')
        #     plt.savefig(img_comp_path)
        #     plt.close()
