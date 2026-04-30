"""
Whitted-Style 光线追踪渲染器
============================
本实验旨在理解光线投射与光线追踪的本质区别，学习如何通过发射次级射线
实现全局光照效果，并将递归算法改写为GPU友好的迭代模式。

实验原理（详见 README.md）：
1. 主光线从摄像机出发击中物体表面
2. 阴影测试：向光源发射暗影射线检测遮挡
3. 材质分支：漫反射计算Phong着色，镜面反射计算反射方向继续追踪
"""

import taichi as ti
import numpy as np

ti.init(arch=ti.vulkan if ti.vulkan else ti.cpu)

RES = 800
INF, EPS = 1e10, 1e-4
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES, RES))

MAT_DIFFUSE, MAT_MIRROR = 1, 2

@ti.func
def intersect_sphere(o, d, center, radius):
    """
    球体光线求交
    参数:
        o: 光线起点
        d: 光线方向（单位向量）
        center: 球心位置
        radius: 球体半径
    返回:
        t: 从起点到交点的距离，如果无交点返回 INF
    """
    co, a = o - center, d.dot(d)
    b, c = 2.0 * co.dot(d), co.dot(co) - radius**2
    det, t = b*b - 4.0*a*c, INF
    if det > 0:
        t1 = (-b - ti.sqrt(det)) / (2.0*a)
        if t1 > EPS:
            t = t1
        else:
            t2 = (-b + ti.sqrt(det)) / (2.0*a)
            if t2 > EPS:
                t = t2
    return t

@ti.func
def intersect_plane(o, d):
    """
    无限大平面光线求交（y = -1.0）
    参数:
        o: 光线起点
        d: 光线方向
    返回:
        t: 从起点到交点的距离
    """
    t = INF
    if abs(d.y) > EPS:
        curr_t = (-1.0 - o.y) / d.y
        if curr_t > EPS:
            t = curr_t
    return t

@ti.kernel
def render(lx: float, ly: float, lz: float, max_bounces: int):
    """
    核心渲染函数：Whitted-Style 光线追踪（迭代实现）

    参数:
        lx, ly, lz: 点光源位置
        max_bounces: 最大光线弹射次数
    """
    light_pos = ti.Vector([lx, ly, lz])

    for i, j in pixels:
        # ========== 主光线生成 ==========
        # 将像素坐标转换为归一化设备坐标（NDC）
        uv = ti.Vector([(i - 0.5 * RES) / RES, (j - 0.5 * RES) / RES])
        # 摄像机位于 (0, 0.5, 6)，朝向 -z 方向
        ray_o = ti.Vector([0.0, 0.5, 6.0])
        ray_d = ti.Vector([uv.x, uv.y - 0.1, -1.0]).normalized()

        # throughput: 光线衰减系数，初始为1.0
        # final_color: 累计的颜色值
        throughput = ti.Vector([1.0, 1.0, 1.0])
        final_color = ti.Vector([0.0, 0.0, 0.0])

        # ========== 迭代光线追踪（替代递归） ==========
        for bounce in range(max_bounces):
            t_min, hit_p, n, mat_id, obj_col = (
                INF, ti.Vector([0.0, 0.0, 0.0]),
                ti.Vector([0.0, 0.0, 0.0]), 0,
                ti.Vector([0.0, 0.0, 0.0])
            )

            # ---------- 场景物体求交 ----------
            # 1. 无限大平面（y = -1.0）- 黑白棋盘格纹理
            tp = intersect_plane(ray_o, ray_d)
            if tp < t_min:
                t_min = tp
                hit_p = ray_o + tp * ray_d
                n = ti.Vector([0.0, 1.0, 0.0])
                mat_id = MAT_DIFFUSE
                # 棋盘格纹理：根据交点坐标的奇偶性判断
                chk = (ti.floor(hit_p.x) + ti.floor(hit_p.z)) % 2
                obj_col = ti.Vector([0.9, 0.9, 0.9]) if chk == 0 else ti.Vector([0.1, 0.1, 0.1])

            # 2. 红色漫反射球（位置: -1.5, 0, 0，半径: 1.0）
            ts1 = intersect_sphere(ray_o, ray_d, ti.Vector([-1.5, 0.0, 0.0]), 1.0)
            if ts1 < t_min:
                t_min = ts1
                hit_p = ray_o + ts1 * ray_d
                mat_id = MAT_DIFFUSE
                obj_col = ti.Vector([0.8, 0.1, 0.1])
                n = (hit_p - ti.Vector([-1.5, 0.0, 0.0])).normalized()

            # 3. 银色镜面球（位置: 1.5, 0, 0，半径: 1.0）
            ts2 = intersect_sphere(ray_o, ray_d, ti.Vector([1.5, 0.0, 0.0]), 1.0)
            if ts2 < t_min:
                t_min = ts2
                hit_p = ray_o + ts2 * ray_d
                mat_id = MAT_MIRROR
                obj_col = ti.Vector([0.9, 0.9, 0.9])
                n = (hit_p - ti.Vector([1.5, 0.0, 0.0])).normalized()

            # ---------- 光线未击中任何物体 ----------
            if t_min == INF:
                final_color += throughput * ti.Vector([0.05, 0.1, 0.2])
                break

            # ---------- 漫反射材质：计算着色并终止 ----------
            if mat_id == MAT_DIFFUSE:
                # 计算光源方向
                l = (light_pos - hit_p).normalized()
                # 暗影射线起点：沿法线偏移 epsilon（避免 Shadow Acne）
                shadow_o = hit_p + n * EPS
                dist = (light_pos - hit_p).norm()

                # 硬阴影检测：检查暗影射线是否被其他物体遮挡
                is_shadow = False
                if intersect_sphere(shadow_o, l, ti.Vector([-1.5, 0.0, 0.0]), 1.0) < dist:
                    is_shadow = True
                if intersect_sphere(shadow_o, l, ti.Vector([1.5, 0.0, 0.0]), 1.0) < dist:
                    is_shadow = True

                # Phong 光照模型：环境光 + 漫反射
                illum = ti.Vector([0.1, 0.1, 0.1])  # 环境光
                if not is_shadow:
                    illum += 0.8 * max(0.0, n.dot(l))  # 漫反射分量

                # 累加颜色（考虑光线衰减）
                final_color += throughput * obj_col * illum
                break

            # ---------- 镜面材质：计算反射方向并继续追踪 ----------
            else:
                # 反射公式: R = L_in - 2(L_in · N)N
                # 注意：这里 d 是入射方向的相反方向（即从交点指向光源）
                # 因此实际使用: R = d - 2(d·N)N，其中 d 是光线方向
                throughput *= 0.8 * obj_col
                ray_o = hit_p + n * EPS  # 沿法线偏移（避免自相交）
                ray_d = ray_d - 2.0 * ray_d.dot(n) * n

        pixels[i, j] = final_color

if __name__ == "__main__":
    window = ti.ui.Window("Whitted Ray Tracer 2026", (RES, RES))
    canvas = window.get_canvas()
    gui = window.get_gui()
    lx, ly, lz, bounces = 2.0, 4.0, 4.0, 3

    while window.running:
        render(lx, ly, lz, bounces)
        gui.begin("Controls", 0.05, 0.05, 0.3, 0.2)
        lx = gui.slider_float("Light X", lx, -5.0, 5.0)
        ly = gui.slider_float("Light Y", ly, 1.0, 8.0)
        lz = gui.slider_float("Light Z", lz, -5.0, 5.0)
        bounces = gui.slider_int("Max Bounces", bounces, 1, 5)
        gui.end()
        canvas.set_image(pixels)
        window.show()