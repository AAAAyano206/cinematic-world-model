"""Use an unmodified 3DRealCar OBJ and ARKit poses for photo reprojection."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np


AR_CAMERA_TO_CV = np.diag([1., -1., -1., 1.])
NEAR = 0.05


@dataclass
class Camera:
    name: str
    path: Path
    size: tuple
    native_size: tuple
    native_k: np.ndarray
    k: np.ndarray
    c2w_ar: np.ndarray
    w2c: np.ndarray
    image: np.ndarray

    def project(self, points):
        xyz = points @ self.w2c[:3, :3].T + self.w2c[:3, 3]
        with np.errstate(divide='ignore', invalid='ignore'):
            uvw = xyz @ self.k.T
            return uvw[:, :2] / uvw[:, 2:3], xyz[:, 2]


def read_camera(path, width):
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise ValueError(f'Cannot read {path}')
    h, w = rgb.shape[:2]
    height = round(width * h / w)
    meta = json.loads(path.with_suffix('.json').read_text())
    k = np.asarray(meta['intrinsics'], float).reshape(3, 3)
    c2w = np.asarray(meta['cameraPoseARFrame'], float).reshape(4, 4)
    if not np.allclose(c2w[3], [0, 0, 0, 1]):
        raise ValueError(f'Expected row-major camera-to-world matrix: {path}')
    if not np.allclose(c2w[:3,:3].T @ c2w[:3,:3], np.eye(3), atol=1e-4):
        raise ValueError(f'Expected rigid pose: {path}')
    # Pixel centers follow the same half-pixel mapping as cv2.resize.
    sx, sy = width / w, height / h
    scale = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    return Camera(path.stem.removeprefix('frame_'), path, (width, height), (w, h),
                  k, scale @ k, c2w, AR_CAMERA_TO_CV @ np.linalg.inv(c2w),
                  cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA))


def read_obj(path):
    vertices, faces = [], []
    with path.open() as obj:
        for line in obj:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'v':
                vertices.append([float(s) for s in fields[1:4]])
            elif fields[0] == 'f':
                indices = [int(field.split('/')[0]) for field in fields[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                faces.extend((indices[0], indices[j], indices[j+1])
                             for j in range(1, len(indices)-1))
    points, triangles = np.asarray(vertices, float), np.asarray(faces, np.int32)
    if not len(points) or not len(triangles) or triangles.min() < 0 or triangles.max() >= len(points):
        raise ValueError(f'Missing or invalid geometry in {path}')
    return points, triangles


def polygon_mask(camera, polygon, annotation_size):
    points = np.asarray(polygon) * (np.asarray(camera.size) / annotation_size)
    mask = np.zeros(camera.image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def sample_mask(mask, uv, z):
    h, w = mask.shape
    valid = (z > NEAR) & np.isfinite(uv).all(axis=1)
    coords = np.rint(np.clip(np.nan_to_num(uv), [-1,-1], [w,h])).astype(int)
    x, y = coords.T
    valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    inside = np.zeros(len(z), bool)
    inside[valid] = mask[y[valid], x[valid]] > 0
    return inside


def isolate_vehicle(points, faces, source_cameras, source_masks):
    """Intersect source silhouette frusta and remove near-horizontal ground facets."""
    center = points[faces].mean(axis=1)
    keep = np.ones(len(faces), bool)
    for camera in source_cameras:
        uv, z = camera.project(center)
        side = max(3, round(camera.size[0] * 25 / 480))
        # The loose source silhouette leaves room for edge drift and coarse polygons.
        expanded = cv2.dilate(source_masks[camera.name], np.ones((side, side), np.uint8))
        keep &= sample_mask(expanded, uv, z)

    edges = points[faces[:, 1:]] - points[faces[:, 0, None]]
    normals = np.cross(edges[:,0], edges[:,1])
    normal_y = np.abs(normals[:,1]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
    ground_candidates = (normal_y > .92) & (center[:,1] < -.43)
    floor_fit = np.column_stack((center[:,0], center[:,2], np.ones(len(center))))
    if np.count_nonzero(ground_candidates) < 30:
        raise ValueError('No ground support for this capture. Adapt the crop or omit it.')
    plane = np.linalg.lstsq(floor_fit[ground_candidates],
                            center[ground_candidates,1], rcond=None)[0]
    for _ in range(3):
        residual = center[:,1] - floor_fit @ plane
        chosen = ground_candidates & (np.abs(residual) < .10)
        if np.count_nonzero(chosen) < 30:
            break
        plane = np.linalg.lstsq(floor_fit[chosen], center[chosen,1], rcond=None)[0]
    above = center[:,1] - floor_fit @ plane
    keep &= (above > -.055) & ~((above < .07) & (normal_y > .72))
    return faces[keep], plane


def rasterize(points, faces, camera):
    """Perspective-correct CPU depth for visible triangulated surface pixels."""
    w, h = camera.size
    uv, z = camera.project(points)
    depth = np.full((h, w), np.inf, dtype=np.float32)
    face_uv, face_z = uv[faces], z[faces]
    valid = (face_z > NEAR).all(axis=1)
    valid &= (face_uv.max(axis=1) >= 0).all(axis=1)
    valid &= (face_uv.min(axis=1) <= [w-1,h-1]).all(axis=1)
    for coords, depths in zip(face_uv[valid], face_z[valid]):
        x0, y0 = np.maximum(np.ceil(coords.min(axis=0)), 0).astype(int)
        x1, y1 = np.minimum(np.floor(coords.max(axis=0)), [w-1,h-1]).astype(int)
        if x0 > x1 or y0 > y1:
            continue
        a, b, c = coords
        dx1, dy1 = b-a
        dx2, dy2 = c-a
        det = dx1*dy2 - dx2*dy1
        if abs(det) < 1e-9:
            continue
        xs, ys = np.arange(x0, x1+1)[None,:]-a[0], np.arange(y0,y1+1)[:,None]-a[1]
        u = (xs*dy2 - ys*dx2) / det
        v = (ys*dx1 - xs*dy1) / det
        hit = (u >= -1e-6) & (v >= -1e-6) & (u+v <= 1+1e-6)
        patch = depth[y0:y1+1, x0:x1+1]
        patch[hit] = np.minimum(patch[hit],
            1 / ((1-u[hit]-v[hit])/depths[0] + u[hit]/depths[1] + v[hit]/depths[2]))
    return depth


def transfer(target, target_depth, sources, source_depths, masks):
    """Backproject target samples and select the visible source of closest angle."""
    y, x = np.nonzero(np.isfinite(target_depth))
    pixels = np.column_stack((x, y, np.ones(len(x))))
    camera_points = (pixels @ np.linalg.inv(target.k).T) * target_depth[y,x,None]
    cv_to_world = np.linalg.inv(target.w2c)
    world = camera_points @ cv_to_world[:3,:3].T + cv_to_world[:3,3]
    target_rays = target.c2w_ar[:3,3] - world
    target_rays /= np.linalg.norm(target_rays, axis=1)[:,None]
    score = np.full(len(x), -np.inf)
    chosen = np.full(len(x), -1, np.int32)
    color = np.zeros((len(x),3), np.uint8)
    for number, source in enumerate(sources):
        uv, z = source.project(world)
        inside = sample_mask(masks[source.name], uv, z)
        w, h = source.size
        coords = np.rint(np.clip(np.nan_to_num(uv), [0,0], [w-1,h-1])).astype(int)
        sx, sy = coords.T
        delta = z - source_depths[source.name][sy,sx]
        rays = source.c2w_ar[:3,3] - world
        rays /= np.maximum(np.linalg.norm(rays, axis=1)[:,None], 1e-12)
        angle = (rays*target_rays).sum(axis=1)
        better = inside & (delta >= -.045) & (delta <= .045) & (angle > score)
        if better.any():
            sub_x, sub_y = np.clip(uv[better], [0,0], [w-1,h-1]).T
            x0, y0 = np.floor(sub_x).astype(int), np.floor(sub_y).astype(int)
            x1, y1 = np.minimum(x0+1,w-1), np.minimum(y0+1,h-1)
            dx, dy = (sub_x-x0)[:,None], (sub_y-y0)[:,None]
            top = (1-dx)*source.image[y0,x0] + dx*source.image[y0,x1]
            bottom = (1-dx)*source.image[y1,x0] + dx*source.image[y1,x1]
            color[better] = np.rint((1-dy)*top + dy*bottom).astype(np.uint8)
            score[better] = angle[better]
            chosen[better] = number
    projected = np.zeros_like(target.image)
    projected[y,x] = color
    used = np.full(target_depth.shape, -1, np.int32)
    used[y,x] = chosen
    return projected, used


def caption(image, title):
    view = cv2.copyMakeBorder(image, 25, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32,32,32))
    cv2.putText(view, title, (9,17), cv2.FONT_HERSHEY_SIMPLEX, .46, (255,255,255), 1, cv2.LINE_AA)
    return view


def section(camera, target_depth, projected, used, annotation, source_ids):
    geometry = np.isfinite(target_depth)
    known = used >= 0
    photo = camera.image
    overlay = photo.copy()
    overlay[geometry] = (.63*photo[geometry] + .37*np.array([235,192,45])).astype(np.uint8)
    metrics = dict(projected_pixels=int(geometry.sum()), colored_pixels=int(known.sum()),
                   geometry_color_coverage=float(known.sum()/max(geometry.sum(),1)),
                   source_pixels={name:int((used==i).sum()) for i,name in enumerate(source_ids)})
    mask_panel = np.full_like(photo, 37)
    mask_panel[geometry] = [130,90,50]
    mask_panel[known] = [174,188,205]
    if annotation is not None:
        hand = annotation.astype(bool)
        union = (geometry | hand).sum()
        fit = known & hand
        metrics.update(silhouette_iou=float((geometry & hand).sum()/max(union,1)),
                       silhouette_recall=float((geometry & hand).sum()/max(hand.sum(),1)),
                       silhouette_precision=float((geometry & hand).sum()/max(geometry.sum(),1)),
                       reference_pixels=int(hand.sum()),
                       reference_color_coverage=float(fit.sum()/max(hand.sum(),1)))
        if fit.any():
            delta = projected[fit].astype(float)-photo[fit]
            mse = (delta**2).mean()
            metrics.update(mae_rgb_255=float(np.abs(delta).mean()),
                           psnr_db=float(10*np.log10(255**2/max(mse,1e-9))))
        contours,_ = cv2.findContours(annotation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (75,245,175), 1)
        cv2.drawContours(mask_panel, contours, -1, (75,245,175), 1)
    return np.hstack([caption(photo, camera.name+'   held-out photo'),
                      caption(overlay, 'Geometry overlay / manual boundary'),
                      caption(projected, 'Reprojected source RGB'),
                      caption(mask_panel, 'Coverage   white = source RGB')]), metrics


def encode_matrix(camera):
    return dict(image=os.path.abspath(camera.path), width=camera.native_size[0],
                height=camera.native_size[1], K=camera.native_k.tolist(),
                camera_to_world_arkit=camera.c2w_ar.tolist(),
                world_to_camera_opencv=camera.w2c.tolist(),
                camera_to_world_opencv=np.linalg.inv(camera.w2c).tolist(),
                projection_opencv=(camera.native_k @ camera.w2c[:3]).tolist())


def write_crop_obj(path, points, faces):
    unique, indices = np.unique(faces, return_inverse=True)
    with path.open('w') as obj:
        obj.write('# Derived from original capture, unchanged ARKit world coordinates\n')
        np.savetxt(obj, points[unique], fmt='v %.7g %.7g %.7g')
        np.savetxt(obj, indices.reshape(-1,3)+1, fmt='f %d %d %d')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--extra', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--width', type=int, default=480)
    args = parser.parse_args()
    if not 160 <= args.width <= 960:
        parser.error('--width must be within 160 to 960')
    start = time.monotonic()
    cv2.setNumThreads(1)
    annotations = json.loads(args.annotations.read_text())
    paths = {p.stem.removeprefix('frame_'):p for folder in [args.capture,*args.extra]
             for p in folder.glob('frame_*.jpg')}
    source_names = list(annotations['source'])
    holdout_names = list(annotations['holdout'])
    if set(source_names) & set(holdout_names) or not source_names or not holdout_names:
        parser.error('source and holdout IDs must be disjoint and nonempty')
    if missing := (set(source_names)|set(holdout_names)) - paths.keys():
        parser.error(f'missing JPGs for {sorted(missing)}')
    cameras = {name:read_camera(path,args.width) for name,path in sorted(paths.items())}
    masks = {name:polygon_mask(cameras[name], poly, annotations['size'])
             for name,poly in {**annotations['source'],**annotations['holdout']}.items() if poly}
    if any(name not in masks for name in source_names):
        parser.error('each source needs a silhouette polygon')
    points, faces = read_obj(args.capture/'export.obj')
    sources = [cameras[name] for name in source_names]
    crop, plane = isolate_vehicle(points, faces, sources, masks)
    if not len(crop):
        raise ValueError('No vehicle geometry survived the source-only filter')
    depth_maps = {c.name:rasterize(points,faces,c) for c in sources}
    args.out.mkdir(parents=True, exist_ok=True)
    write_crop_obj(args.out/'vehicle_world.obj', points, crop)
    camera_json = dict(world='original OBJ / right-handed ARKit world, nominal meters, +Y up',
                       mesh_to_world=np.eye(4).tolist(),
                       mesh_original=str((args.capture/'export.obj').resolve()),
                       mesh_vehicle='vehicle_world.obj',
                       projection='u,v = (K @ world_to_camera_opencv[:3] @ [X,Y,Z,1]) divided by z',
                       cameras={name:encode_matrix(camera) for name,camera in cameras.items()})
    (args.out/'cameras.json').write_text(json.dumps(camera_json,indent=2)+'\n')
    metrics = dict(source_ids=source_names, holdout_ids=holdout_names,
                   raw_vertices=len(points), raw_faces=len(faces), vehicle_faces=len(crop),
                   ground_y_ax_bz_c=plane.tolist(), width=args.width, holdout={})
    rows = []
    for name in holdout_names:
        camera = cameras[name]
        td = rasterize(points,crop,camera)
        rgb, used = transfer(camera,td,sources,depth_maps,{n:masks[n] for n in source_names})
        row, stats = section(camera,td,rgb,used,masks.get(name),source_names)
        if name in masks:
            # Fixed world-space translation is a negative control, never used in fitting.
            shifted = rasterize(points + [.25,0,0],crop,camera)
            shifted_mask = np.isfinite(shifted)
            actual = masks[name].astype(bool)
            stats['silhouette_iou_if_world_x_shifted_25cm'] = float(
                (shifted_mask & actual).sum()/max((shifted_mask | actual).sum(),1))
        center = points[crop].reshape(-1,3).mean(axis=0)
        target_ray = camera.c2w_ar[:3,3] - center
        source_rays = np.array([source.c2w_ar[:3,3]-center for source in sources])
        cosines = source_rays @ target_ray / (np.linalg.norm(source_rays,axis=1)*np.linalg.norm(target_ray))
        stats['camera_angles_about_vehicle_center_deg'] = dict(
            zip(source_names,np.degrees(np.arccos(np.clip(cosines,-1,1))).tolist()))
        metrics['holdout'][name] = stats
        rows.append(row)
        cv2.imwrite(str(args.out/f'holdout_{name}.jpg'),row,[cv2.IMWRITE_JPEG_QUALITY,92])
        print(name, json.dumps(stats), flush=True)
    cv2.imwrite(str(args.out/'holdout_comparison.jpg'),np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,91])
    metrics['seconds'] = round(time.monotonic()-start,2)
    (args.out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__ == '__main__':
    main()
