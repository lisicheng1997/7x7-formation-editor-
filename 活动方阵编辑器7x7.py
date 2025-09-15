import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import json
import os
import copy
from matplotlib.widgets import Button
import tkinter as tk
from tkinter import messagebox, simpledialog
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

class ActiveSquareEditor7x7:
    def __init__(self):
        self.grid_size = 7  # 7x7主线
        self.sub_grid_step = 0.5  # 0.5细分
        self.positions = []  # 当前标注的位置
        self.max_positions = 100  # 增加最大位置数
        self.formations = {}
        self.current_formation_name = None
        self.snap_to_grid = True  # 网格吸附开关
        self.snap_distance = 0.1  # 吸附距离

        # 新增：状态缓存功能
        self.state_cache = []  # 状态缓存栈
        self.cache_index = -1   # 当前状态索引
        self.max_cache_size = 50  # 最大缓存数量

        # 新增：起始站位和最佳位移功能
        self.initial_positions = []  # 起始站位
        self.show_displacement_arrows = False  # 是否显示位移箭头
        self.displacement_mode = False  # 位移分析模式

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        self.setup_interface()

    def setup_interface(self):
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.fig.canvas.manager.set_window_title('7x7活动方阵编辑器 - 自由标定版')
        self.draw_grid()
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.add_control_buttons()
        self.update_status()

    def draw_grid(self):
        self.ax.clear()
        self.ax.set_xlim(-0.5, self.grid_size-0.5)
        self.ax.set_ylim(-0.5, self.grid_size-0.5)
        self.ax.set_aspect('equal')

        # 主线
        for i in range(self.grid_size):
            self.ax.axhline(y=i, color='gray', linewidth=1.2)
            self.ax.axvline(x=i, color='gray', linewidth=1.2)

        # 虚线（0.5, 1.5, ...）
        for i in range(self.grid_size-1):
            self.ax.axhline(y=i+0.5, color='lightgray', linewidth=0.8, linestyle='dashed')
            self.ax.axvline(x=i+0.5, color='lightgray', linewidth=0.8, linestyle='dashed')

        # 可选：显示参考点
        if hasattr(self, 'show_reference_points') and self.show_reference_points:
            # 交点
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    self.ax.plot(i, j, 'o', markersize=3, color='blue', alpha=0.2)
            # 格心
            for i in range(self.grid_size-1):
                for j in range(self.grid_size-1):
                    self.ax.plot(i+0.5, j+0.5, 's', markersize=3, color='green', alpha=0.2)

        self.draw_positions()
        snap_status = "开启" if self.snap_to_grid else "关闭"
        self.ax.set_title(f'7x7活动方阵编辑器 - 已标注: {len(self.positions)} | 网格吸附: {snap_status} (按G切换)',
                         fontsize=14, fontweight='bold')

    def draw_positions(self):
        for idx, (x, y) in enumerate(self.positions):
            circle = patches.Circle((x, y), 0.15, color='red', alpha=0.9, zorder=5)
            self.ax.add_patch(circle)
            self.ax.text(x, y, str(idx+1), ha='center', va='center',
                        fontsize=7, color='white', fontweight='bold', zorder=6)

        # 新增：绘制起始站位和最佳位移箭头
        if self.displacement_mode and len(self.initial_positions) == len(self.positions):
            # 计算最佳位移
            cost_matrix = cdist(self.initial_positions, self.positions, metric='euclidean')
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            total_displacement = cost_matrix[row_ind, col_ind].sum()

            # 绘制位移箭头
            for i, (start_idx, end_idx) in enumerate(zip(row_ind, col_ind)):
                start_pos = self.initial_positions[start_idx]
                end_pos = self.positions[end_idx]
                arrow = patches.FancyArrowPatch(start_pos, end_pos, connectionstyle="arc3,rad=.2",
                                                color='blue', linewidth=1.5, alpha=0.7, mutation_scale=10)
                self.ax.add_patch(arrow)
                # 标注位移距离
                mid_point = ((start_pos[0] + end_pos[0]) / 2, (start_pos[1] + end_pos[1]) / 2)
                self.ax.text(mid_point[0], mid_point[1], f"{cost_matrix[start_idx, end_idx]:.2f}",
                            ha='center', va='center', fontsize=8, color='blue', fontweight='bold')

            # 显示总位移
            self.ax.text(3.5, 7.2, f"总位移: {total_displacement:.2f}", ha='center', va='center',
                        fontsize=10, color='blue', fontweight='bold')

    def snap_to_nearest_grid(self, x, y):
        """将坐标吸附到最近的网格点"""
        if not self.snap_to_grid:
            return x, y

        # 计算所有可能的网格坐标
        grid_coords = []

        # 整数坐标 (0, 1, 2, ...)
        for i in range(self.grid_size):
            grid_coords.append(i)

        # 0.5坐标 (0.5, 1.5, 2.5, ...)
        for i in range(self.grid_size-1):
            grid_coords.append(i + 0.5)

        # 找最近的x和y坐标
        nearest_x = min(grid_coords, key=lambda gx: abs(gx - x))
        nearest_y = min(grid_coords, key=lambda gy: abs(gy - y))

        # 如果距离太远就不吸附
        if abs(nearest_x - x) > self.snap_distance:
            nearest_x = x
        if abs(nearest_y - y) > self.snap_distance:
            nearest_y = y

        return nearest_x, nearest_y

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        # 确保点击在有效范围内
        if (event.xdata < -0.5 or event.xdata > self.grid_size-0.5 or
            event.ydata < -0.5 or event.ydata > self.grid_size-0.5):
            return

        # 获取点击位置（可能经过网格吸附）
        click_x, click_y = self.snap_to_nearest_grid(event.xdata, event.ydata)
        click_pos = (click_x, click_y)

        # 保存当前状态到缓存（在进行修改之前）
        if self.cache_index >= 0:
            self.save_state_to_cache()

        if event.button == 1:  # 左键添加
            # 检查是否已存在相同位置（允许一定误差）
            existing = False
            for pos in self.positions:
                if abs(pos[0] - click_x) < 0.05 and abs(pos[1] - click_y) < 0.05:
                    existing = True
                    break

            if not existing and len(self.positions) < self.max_positions:
                self.positions.append(click_pos)
                self.draw_grid()
                self.update_status()

        elif event.button == 3:  # 右键删除
            # 找到最近的位置进行删除
            if self.positions:
                min_dist = float('inf')
                nearest_idx = -1
                for idx, pos in enumerate(self.positions):
                    dist = np.hypot(click_x - pos[0], click_y - pos[1])
                    if dist < min_dist:
                        min_dist = dist
                        nearest_idx = idx

                if nearest_idx >= 0 and min_dist < 0.3:  # 删除距离阈值
                    self.positions.pop(nearest_idx)
                    self.draw_grid()
                    self.update_status()

        plt.draw()

    def on_key_press(self, event):
        """键盘事件处理"""
        if event.key.lower() == 'g':
            self.snap_to_grid = not self.snap_to_grid
            self.draw_grid()
            plt.draw()
            print(f"网格吸附: {'开启' if self.snap_to_grid else '关闭'}")
        elif event.key.lower() == 'r':
            self.show_reference_points = not hasattr(self, 'show_reference_points') or not self.show_reference_points
            self.draw_grid()
            plt.draw()
            print(f"参考点显示: {'开启' if self.show_reference_points else '关闭'}")
        elif event.key.lower() == 'd':
            # 切换位移分析模式
            self.displacement_mode = not self.displacement_mode
            if self.displacement_mode:
                # 记录起始站位
                self.initial_positions = self.positions.copy()
                print("位移分析模式: 开启")
            else:
                print("位移分析模式: 关闭")
            self.draw_grid()
            plt.draw()
        elif event.key.lower() == 'z':
            # 撤销上一步操作
            if self.cache_index > 0:
                self.cache_index -= 1
                self.positions = copy.deepcopy(self.state_cache[self.cache_index])
                self.draw_grid()
                self.update_status()
                plt.draw()
                print("撤销一步")
            else:
                print("无法撤销，已是最初始状态")
        elif event.key.lower() == 'y':
            # 重做操作
            if self.cache_index < len(self.state_cache) - 1:
                self.cache_index += 1
                self.positions = copy.deepcopy(self.state_cache[self.cache_index])
                self.draw_grid()
                self.update_status()
                plt.draw()
                print("重做一步")
            else:
                print("无法重做，已是最新状态")

    def add_control_buttons(self):
        plt.subplots_adjust(bottom=0.15)

        ax_save = plt.axes([0.05, 0.05, 0.08, 0.04])
        self.btn_save = Button(ax_save, '保存队形')
        self.btn_save.on_clicked(self.save_formation)

        ax_load = plt.axes([0.15, 0.05, 0.08, 0.04])
        self.btn_load = Button(ax_load, '加载队形')
        self.btn_load.on_clicked(self.load_formation)

        ax_clear = plt.axes([0.25, 0.05, 0.08, 0.04])
        self.btn_clear = Button(ax_clear, '清空')
        self.btn_clear.on_clicked(self.clear_positions)

        ax_list = plt.axes([0.35, 0.05, 0.08, 0.04])
        self.btn_list = Button(ax_list, '队形列表')
        self.btn_list.on_clicked(self.show_formation_list)

        ax_snap = plt.axes([0.45, 0.05, 0.08, 0.04])
        self.btn_snap = Button(ax_snap, '网格吸附')
        self.btn_snap.on_clicked(self.toggle_snap)

        ax_export = plt.axes([0.55, 0.05, 0.08, 0.04])
        self.btn_export = Button(ax_export, '导出坐标')
        self.btn_export.on_clicked(self.export_coordinates)

        ax_cache = plt.axes([0.65, 0.05, 0.08, 0.04])
        self.btn_cache = Button(ax_cache, '状态缓存')
        self.btn_cache.on_clicked(self.toggle_cache)

        ax_disp = plt.axes([0.75, 0.05, 0.08, 0.04])
        self.btn_disp = Button(ax_disp, '位移分析')
        self.btn_disp.on_clicked(self.toggle_displacement)

    def toggle_snap(self, event):
        """切换网格吸附"""
        self.snap_to_grid = not self.snap_to_grid
        self.draw_grid()
        plt.draw()

    def export_coordinates(self, event):
        """导出当前位置坐标"""
        if not self.positions:
            messagebox.showwarning("警告", "没有标注任何位置！")
            return

        coord_text = "当前队形坐标:\n\n"
        for idx, (x, y) in enumerate(self.positions):
            coord_text += f"{idx+1}: ({x:.1f}, {y:.1f})\n"

        # 保存到文件
        filename = f"队形坐标_{len(self.positions)}人.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(coord_text)

        messagebox.showinfo("成功", f"坐标已导出到 {filename}")

    def save_formation(self, event):
        if len(self.positions) == 0:
            messagebox.showwarning("警告", "没有标注任何位置！")
            return
        root = tk.Tk()
        root.withdraw()
        name = simpledialog.askstring("保存队形", "请输入队形名称:")
        root.destroy()
        if name:
            self.formations[name] = self.positions.copy()
            self.save_to_file()
            messagebox.showinfo("成功", f"队形'{name}'已保存！共{len(self.positions)}个位置")

    def load_formation(self, event):
        if not self.formations:
            messagebox.showwarning("警告", "没有已保存的队形！")
            return

        # 保存当前状态到缓存
        if self.cache_index >= 0:
            self.save_state_to_cache()

        root = tk.Tk()
        root.withdraw()
        formation_names = list(self.formations.keys())
        choice = simpledialog.askstring("加载队形", f"请输入要加载的队形名称:\n可选: {', '.join(formation_names)}")
        root.destroy()
        if choice and choice in self.formations:
            self.positions = self.formations[choice].copy()
            self.current_formation_name = choice
            self.draw_grid()
            self.update_status()
            plt.draw()
            messagebox.showinfo("成功", f"队形'{choice}'已加载！")
        elif choice:
            messagebox.showerror("错误", f"未找到队形'{choice}'")

    def clear_positions(self, event):
        # 保存状态到缓存
        if self.cache_index >= 0:
            self.save_state_to_cache()

        if messagebox.askyesno("确认", "确定要清空所有位置吗？"):
            self.positions = []
            self.current_formation_name = None
            self.draw_grid()
            self.update_status()
            plt.draw()

    def show_formation_list(self, event):
        if not self.formations:
            messagebox.showinfo("信息", "暂无保存的队形")
            return
        list_text = "已保存的队形:\n\n"
        for name, positions in self.formations.items():
            list_text += f"• {name}: {len(positions)}个位置\n"
        messagebox.showinfo("队形列表", list_text)

    def update_status(self):
        self.fig.suptitle(f'7x7活动方阵编辑器 - 已标注: {len(self.positions)}', fontsize=16, fontweight='bold')

    def save_to_file(self):
        with open('活动方阵数据_7x7.json', 'w', encoding='utf-8') as f:
            json.dump(self.formations, f, ensure_ascii=False, indent=2)

    def load_from_file(self):
        try:
            with open('活动方阵数据_7x7.json', 'r', encoding='utf-8') as f:
                self.formations = json.load(f)
        except FileNotFoundError:
            self.formations = {}

    def toggle_cache(self, event):
        """切换状态缓存"""
        if self.cache_index == -1:
            # 初始化缓存
            self.state_cache = [copy.deepcopy(self.positions)]
            self.cache_index = 0
            messagebox.showinfo("状态缓存", "状态缓存已启用")
        else:
            # 清空缓存
            self.state_cache = []
            self.cache_index = -1
            messagebox.showinfo("状态缓存", "状态缓存已禁用")

    def toggle_displacement(self, event):
        """切换位移分析"""
        self.displacement_mode = not self.displacement_mode
        if self.displacement_mode:
            # 记录起始站位
            self.initial_positions = self.positions.copy()
            messagebox.showinfo("位移分析", "位移分析模式已启用")
        else:
            messagebox.showinfo("位移分析", "位移分析模式已禁用")
        self.draw_grid()
        plt.draw()

    def save_state_to_cache(self):
        """保存当前状态到缓存"""
        if self.cache_index >= 0:
            # 删除当前索引之后的所有缓存（新的分支）
            self.state_cache = self.state_cache[:self.cache_index + 1]

            # 添加新状态
            self.state_cache.append(copy.deepcopy(self.positions))
            self.cache_index += 1

            # 限制缓存大小
            if len(self.state_cache) > self.max_cache_size:
                self.state_cache.pop(0)
                self.cache_index -= 1

    def analyze_displacement(self):
        """分析位移并返回详细信息"""
        if not self.displacement_mode or len(self.initial_positions) != len(self.positions):
            return None

        # 计算最佳位移
        cost_matrix = cdist(self.initial_positions, self.positions, metric='euclidean')
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        displacement_info = {
            'total_displacement': cost_matrix[row_ind, col_ind].sum(),
            'average_displacement': cost_matrix[row_ind, col_ind].mean(),
            'max_displacement': cost_matrix[row_ind, col_ind].max(),
            'min_displacement': cost_matrix[row_ind, col_ind].min(),
            'assignments': list(zip(row_ind, col_ind)),
            'distances': cost_matrix[row_ind, col_ind]
        }

        return displacement_info

    def export_displacement_analysis(self, event):
        """导出位移分析报告"""
        if not self.displacement_mode:
            messagebox.showwarning("警告", "请先启用位移分析模式！")
            return

        info = self.analyze_displacement()
        if info is None:
            messagebox.showwarning("警告", "起始位置和当前位置数量不匹配！")
            return

        import datetime
        report = f"""位移分析报告
生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

总体统计:
- 总位移距离: {info['total_displacement']:.2f}
- 平均位移距离: {info['average_displacement']:.2f}
- 最大位移距离: {info['max_displacement']:.2f}
- 最小位移距离: {info['min_displacement']:.2f}
- 参与人员数量: {len(info['assignments'])}

详细位移信息:
"""

        for i, (start_idx, end_idx) in enumerate(info['assignments']):
            start_pos = self.initial_positions[start_idx]
            end_pos = self.positions[end_idx]
            distance = info['distances'][i]
            report += f"人员{start_idx+1}: ({start_pos[0]:.1f}, {start_pos[1]:.1f}) → ({end_pos[0]:.1f}, {end_pos[1]:.1f}) 距离: {distance:.2f}\n"

        filename = f"位移分析报告_{len(self.positions)}人.txt"
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report)

        messagebox.showinfo("成功", f"位移分析报告已导出到 {filename}")

    def run(self):
        self.load_from_file()
        print("🎲 7x7活动方阵编辑器已启动！(自由标定版)")
        print("• 左键点击: 在任意位置添加人员")
        print("• 右键点击: 删除最近的人员位置")
        print("• 按G键: 切换网格吸附开关")
        print("• 按R键: 切换参考点显示")
        print("• 按D键: 切换位移分析模式")
        print("• 按Z键: 撤销上一步操作")
        print("• 按Y键: 重做操作")
        print("• 使用底部按钮进行各种操作")
        plt.show()

if __name__ == "__main__":
    editor = ActiveSquareEditor7x7()
    editor.run()
