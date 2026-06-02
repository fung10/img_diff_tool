"""用戶界面模組 (PyQt6)"""
import sys
import os
import json
import threading
import queue
import copy
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from .ai_grouping import SmartGrouper

import random
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QSplitter, QGroupBox, QLabel, QProgressBar, QSlider, QSpinBox, 
    QDoubleSpinBox, QComboBox, QCheckBox, QPushButton, QTreeWidget, 
    QTreeWidgetItem, QTabWidget, QTextEdit, QScrollArea, QListWidget, 
    QListWidgetItem, QAbstractItemView, QDialog, QMessageBox, QFileDialog,
    QGridLayout, QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QPixmap, QImage, QIcon, QFont, QColor, QCursor

from .core import Processor
from .verify import VerificationEngine

import diff_tool_core

# PIL Image 轉 PyQt QPixmap
def pil2pixmap(im):
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    data = im.tobytes("raw", "RGBA")
    qim = QImage(data, im.width, im.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qim)

class DragContainer(QWidget):
    """背景容器"""
    def dragEnterEvent(self, event):
        event.acceptProposedAction()
        if hasattr(self.window(), 'check_drag_scroll'):
            self.window().check_drag_scroll()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()
        if hasattr(self.window(), 'check_drag_scroll'):
            self.window().check_drag_scroll()

    def dragLeaveEvent(self, event):
        if hasattr(self.window(), 'stop_drag_scroll'):
            self.window().stop_drag_scroll()

    def dropEvent(self, event):
        # 拒絕丟在空白處，使圖片自動飛回原位
        event.ignore() 
        if hasattr(self.window(), 'stop_drag_scroll'):
            self.window().stop_drag_scroll()


class FlowListWidget(QListWidget):
    """流式圖片列表"""
    def __init__(self, scroll_area=None, parent=None):
        super().__init__(parent)
        self.parent_scroll_area = scroll_area 
        
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setMovement(QListWidget.Movement.Free) 
        self.setIconSize(QSize(100, 100))
        self.setSpacing(10)
        self.setResizeMode(QListWidget.ResizeMode.Adjust) 
        
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        self.model().rowsInserted.connect(self._delayed_update_height)
        self.model().rowsRemoved.connect(self._delayed_update_height)

    def dragEnterEvent(self, event):
        if event.source() and isinstance(event.source(), FlowListWidget):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)
            
        if hasattr(self.window(), 'check_drag_scroll'):
            self.window().check_drag_scroll()

    def dragMoveEvent(self, event):
        if event.source() and isinstance(event.source(), FlowListWidget):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)
            
        if hasattr(self.window(), 'check_drag_scroll'):
            self.window().check_drag_scroll()

    def dragLeaveEvent(self, event):
        super().dragLeaveEvent(event)
        if hasattr(self.window(), 'stop_drag_scroll'):
            self.window().stop_drag_scroll()

    def dropEvent(self, event):
        source = event.source()
        if source and isinstance(source, FlowListWidget):
            if source == self:
                # 拒絕同組內部拖曳，防止排列混亂
                event.ignore()
            else:
                # 暫停畫面渲染
                self.setUpdatesEnabled(False)
                source.setUpdatesEnabled(False)

                # 轉移項目
                items_to_move = source.selectedItems()
                for item in items_to_move:
                    taken_item = source.takeItem(source.row(item))
                    self.addItem(taken_item)
                
                self.sortItems(Qt.SortOrder.AscendingOrder)
                
                if hasattr(self.window(), 'update_group_titles'):
                    self.window().update_group_titles()
                    
                self.setUpdatesEnabled(True)
                source.setUpdatesEnabled(True)

                event.acceptProposedAction()
                
                self._delayed_update_height()
                source._delayed_update_height()
                
            if hasattr(self.window(), 'stop_drag_scroll'):
                self.window().stop_drag_scroll()
        else:
            super().dropEvent(event)

    def _delayed_update_height(self, *args):
        QTimer.singleShot(10, self.update_height)

    def update_height(self):
        self.doItemsLayout() 
        if self.count() == 0:
            self.setFixedHeight(130) 
            return
            
        max_bottom = 0
        for i in range(self.count()):
            rect = self.visualItemRect(self.item(i))
            if rect.bottom() > max_bottom:
                max_bottom = rect.bottom()
                
        self.setFixedHeight(max_bottom + 15)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._delayed_update_height()

class ScalableImageLabel(QLabel):
    """縮放圖片標籤"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._original_pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background-color: #2b2b2b; border: 1px solid #555;")

    def setPixmap(self, pixmap):
        self._original_pixmap = pixmap
        self._update_scaled_pixmap()

    def clear(self):
        self._original_pixmap = None
        super().clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self):
        if self._original_pixmap and not self._original_pixmap.isNull():
            if self.width() > 0 and self.height() > 0:
                scaled = self._original_pixmap.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                super().setPixmap(scaled)
        else:
            super().setPixmap(QPixmap())

class DiffDetailDialog(QDialog):
    def __init__(self, stats, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"詳情: {stats['filename']}")
        self.resize(1200, 800)
        
        layout = QVBoxLayout(self)
        
        info_group = QGroupBox("詳細差異分析數據")
        info_layout = QGridLayout(info_group)
        
        target = stats['target_img']
        recon = stats['reconstructed_img']
        
        info_layout.addWidget(QLabel("<b>圖片尺寸:</b>"), 0, 0)
        info_layout.addWidget(QLabel(f"{target.size[0]} x {target.size[1]}"), 0, 1)
        info_layout.addWidget(QLabel("<b>總像素數:</b>"), 0, 2)
        info_layout.addWidget(QLabel(f"{stats.get('total_pixels',0):,} px"), 0, 3)
        
        info_layout.addWidget(QLabel("<b>差異像素數:</b>"), 1, 0)
        diff_color = "red" if stats['diff_count'] > 0 else "green"
        lbl_err = QLabel(f"<font color='{diff_color}'>{stats['diff_count']:,} ({stats.get('diff_percent',0):.5f}%)</font>")
        info_layout.addWidget(lbl_err, 1, 1)
        
        info_layout.addWidget(QLabel("<b>平均誤差 (MAE):</b>"), 1, 2)
        info_layout.addWidget(QLabel(f"{stats['mae']:.6f}"), 1, 3)
        
        info_layout.addWidget(QLabel("<b>最大通道差異 (RGBA):</b>"), 2, 0)
        rgba_str = f"R:{stats['max_rgba'][0]}  G:{stats['max_rgba'][1]}  B:{stats['max_rgba'][2]}  A:{stats['max_rgba'][3]}"
        info_layout.addWidget(QLabel(rgba_str), 2, 1, 1, 3)
        layout.addWidget(info_group)
        
        sample_group = QGroupBox("差異像素採樣 (前 10 個)")
        sample_layout = QVBoxLayout(sample_group)
        self.sample_tree = QTreeWidget()
        self.sample_tree.setHeaderLabels(["座標 (X, Y)", "原圖 [R, G, B, A]", "還原 [R, G, B, A]", "差值 [R, G, B, A]"])
        self.sample_tree.setFixedHeight(150)
        
        if 'sample_diffs' in stats and stats['sample_diffs']:
            for s in stats['sample_diffs']:
                item = QTreeWidgetItem([f"({s['x']}, {s['y']})", str(s['orig']), str(s['recon']), str(s['delta'])])
                self.sample_tree.addTopLevelItem(item)
        else:
            self.sample_tree.addTopLevelItem(QTreeWidgetItem(["無差異", "-", "-", "-"]))
            
        sample_layout.addWidget(self.sample_tree)
        layout.addWidget(sample_group)
        
        img_layout = QHBoxLayout()
        if recon:
            diff_img = ImageChops.difference(target, recon)
            diff_data = np.array(diff_img)
            mask = np.any(diff_data > 0, axis=2)
            vis_diff = np.zeros_like(diff_data)
            vis_diff[mask] = [255, 0, 255, 255]
            vis_img = Image.fromarray(vis_diff.astype('uint8'), 'RGBA')
            
            imgs = [target, recon, vis_img]
            labels = ["原始圖片 (Original)", "內存還原 (Reconstructed)", "差異分布 (Magenta=Diff)"]
            
            for i, img in enumerate(imgs):
                v_box = QVBoxLayout()
                lbl_title = QLabel(f"<b>{labels[i]}</b>")
                lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
                v_box.addWidget(lbl_title)
                
                display_img = img.copy()
                display_img.thumbnail((380, 500), Image.Resampling.LANCZOS)
                pixmap = pil2pixmap(display_img)
                
                lbl_img = QLabel()
                lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl_img.setPixmap(pixmap)
                v_box.addWidget(lbl_img)
                img_layout.addLayout(v_box)
        else:
            lbl_fail = QLabel("<font color='red'>無法顯示圖片 (還原失敗)</font>")
            img_layout.addWidget(lbl_fail)
            
        layout.addLayout(img_layout)


class ReviewWindow(QDialog):
    def __init__(self, parent, raw_groups, app_instance):
        super().__init__(parent)
        self.setWindowTitle("分組審查與手動調整 (原生拖曳支援)")
        self.resize(1400, 850)
        self.app = app_instance
        self.groups = copy.deepcopy(raw_groups)
        self.thumbnail_cache = {}
        self.list_widgets = []
        
        # 全局平滑滾動計時器
        self.scroll_timer = QTimer(self)
        self.scroll_timer.timeout.connect(self._do_auto_scroll)
        self.scroll_direction = 0
        
        self.setup_ui()
        self.refresh_gallery()

    def setup_ui(self):
        main_layout = QVBoxLayout(self)
        
        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("💡 提示: 用方向鍵移動選取可預覽大圖，按住縮圖可自由拖曳到其他組別。"))
        top_layout.addStretch()
        
        btn_new_group = QPushButton("➕ 新增空白組")
        btn_new_group.clicked.connect(self.add_empty_group)
        top_layout.addWidget(btn_new_group)
        
        btn_confirm = QPushButton("✅ 確認分組並開始處理")
        btn_confirm.setStyleSheet("font-weight: bold; color: white; background-color: #0078D7; padding: 5px 15px;")
        btn_confirm.clicked.connect(self.on_confirm)
        top_layout.addWidget(btn_confirm)
        main_layout.addLayout(top_layout)
        
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        
        # 將背景替換為可以接收拖曳的 DragContainer
        self.gallery_widget = DragContainer()
        self.gallery_widget.setAcceptDrops(True)
        
        self.gallery_layout = QVBoxLayout(self.gallery_widget)
        self.gallery_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll_area.setWidget(self.gallery_widget)
        splitter.addWidget(self.scroll_area)
        
        preview_group = QGroupBox("大圖預覽")
        preview_layout = QVBoxLayout(preview_group)
        self.lbl_preview_name = QLabel("請選擇圖片")
        self.lbl_preview_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_name.setStyleSheet("font-weight: bold;")
        preview_layout.addWidget(self.lbl_preview_name)
        
        self.lbl_preview_img = QLabel()
        self.lbl_preview_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_img.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.lbl_preview_img)
        
        splitter.addWidget(preview_group)
        splitter.setSizes([800, 600])
        main_layout.addWidget(splitter)

    # ------------------ 全局滾動邏輯 ------------------
    def check_drag_scroll(self):
        """檢查滑鼠的全局座標，如果在上下邊緣則啟動滾動"""
        global_pos = QCursor.pos()
        viewport = self.scroll_area.viewport()
        viewport_pos = viewport.mapFromGlobal(global_pos)
        
        margin = 60 # 距離邊緣 60px 開始觸發滾動
        
        if viewport_pos.y() < margin:
            self.scroll_direction = -1
            if not self.scroll_timer.isActive(): 
                self.scroll_timer.start(20) # 每 20 毫秒滾動一次
        elif viewport_pos.y() > viewport.height() - margin:
            self.scroll_direction = 1
            if not self.scroll_timer.isActive(): 
                self.scroll_timer.start(20)
        else:
            self.scroll_timer.stop()

    def stop_drag_scroll(self):
        self.scroll_timer.stop()

    def _do_auto_scroll(self):
        vbar = self.scroll_area.verticalScrollBar()
        # 每次推進 15px，達成順滑視覺效果
        vbar.setValue(vbar.value() + self.scroll_direction * 15)

    # ------------------ 分組與介面邏輯 ------------------
    def sync_groups_from_ui(self):
        """將目前畫面上的拖曳結果同步回字典，防止刷新時遺失進度"""
        new_groups = {}
        for lw in self.list_widgets:
            g_name = lw.group_name
            files = []
            for i in range(lw.count()):
                path = lw.item(i).data(Qt.ItemDataRole.UserRole)
                if path:
                    files.append(path)
            new_groups[g_name] = files
        self.groups = new_groups

    def update_group_titles(self):
        """當拖曳完成後，即時更新每個 GroupBox 上的數量顯示"""
        for lw in self.list_widgets:
            gb = lw.parent()
            if isinstance(gb, QGroupBox):
                gb.setTitle(f"{lw.group_name} ({lw.count()} 張)")

    def add_empty_group(self):
        self.sync_groups_from_ui()
        new_idx = 1
        while f"ManualGroup_{new_idx}" in self.groups:
            new_idx += 1
        self.groups[f"ManualGroup_{new_idx}"] = []
        self.refresh_gallery()

    def get_thumbnail(self, path, size=(100, 100)):
        if path in self.thumbnail_cache:
            return self.thumbnail_cache[path]
        try:
            img = Image.open(path).convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            bg.thumbnail(size, Image.Resampling.LANCZOS)
            icon = QIcon(pil2pixmap(bg))
            self.thumbnail_cache[path] = icon
            return icon
        except:
            return QIcon()

    def on_item_changed(self, current_item, previous_item):
        if current_item is not None:
            self.show_large_preview(current_item)

    def show_large_preview(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
            
        if getattr(self, '_current_preview_path', None) == path:
            return
        self._current_preview_path = path
        
        self.lbl_preview_name.setText(os.path.basename(path))
        try:
            img = Image.open(path).convert("RGBA")
            bg = Image.new("RGB", img.size, (50, 50, 50))
            bg.paste(img, mask=img.split()[3])
            
            pw = max(100, self.lbl_preview_img.width() - 20)
            ph = max(100, self.lbl_preview_img.height() - 20)
            bg.thumbnail((pw, ph), Image.Resampling.LANCZOS)
            self.lbl_preview_img.setPixmap(pil2pixmap(bg))
        except Exception as e:
            self.lbl_preview_name.setText(f"預覽失敗: {e}")

    def refresh_gallery(self):
        while self.gallery_layout.count():
            child = self.gallery_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        self.list_widgets.clear()
        
        to_delete = [k for k, v in self.groups.items() if len(v) == 0 and not k.startswith("ManualGroup")]
        for k in to_delete:
            del self.groups[k]

        for g_name, file_list in sorted(self.groups.items()):
            gb = QGroupBox(f"{g_name} ({len(file_list)} 張)")
            gb_layout = QVBoxLayout(gb)
            gb_layout.setContentsMargins(5, 5, 5, 5)
            
            list_widget = FlowListWidget(scroll_area=self.scroll_area)
            list_widget.group_name = g_name 
            list_widget.currentItemChanged.connect(self.on_item_changed)
            list_widget.itemClicked.connect(self.show_large_preview)
            
            for path in file_list:
                short_name = os.path.basename(path)
                if len(short_name) > 15: short_name = short_name[:12] + "..."
                
                item = QListWidgetItem(self.get_thumbnail(path), short_name)
                item.setToolTip(os.path.basename(path))
                item.setData(Qt.ItemDataRole.UserRole, path)
                list_widget.addItem(item)
                
            gb_layout.addWidget(list_widget)
            self.gallery_layout.addWidget(gb)
            self.list_widgets.append(list_widget)

    def on_confirm(self):
        final_groups = {}
        used_names = set()

        for lw in self.list_widgets:
            files = []
            for i in range(lw.count()):
                path = lw.item(i).data(Qt.ItemDataRole.UserRole)
                if path:
                    files.append(path)
                
            if not files:
                continue

            # 組內按檔名重新排序
            files.sort(key=lambda x: os.path.basename(x))

            # 使用第一張圖片檔名當作組名
            base_name = os.path.basename(files[0])

            # 簡單防重覆機制
            new_g_name = base_name
            counter = 1
            while new_g_name in used_names:
                new_g_name = f"{base_name}_{counter}"
                counter += 1
                
            used_names.add(new_g_name)
            final_groups[new_g_name] = files
                
        self.app.current_raw_groups = final_groups
        self.accept()
        self.app.start_processing()

    def reject(self):
        reply = QMessageBox.question(self, "取消確認", "確定要放棄當前的分組並返回嗎？這將不會進行後續處理。")
        if reply == QMessageBox.StandardButton.Yes:
            self.app.processing_state = "idle"
            self.app.set_progress_mode('determinate')
            self.app.progress.setValue(0)
            self.app.lbl_status.setText("已取消分組。")
            super().reject()

class AdvancedDiffTool(QMainWindow): 
    def __init__(self):
        super().__init__()
        self.setWindowTitle("圖片差分提取工具 V20.12 (PyQt6 極速重構版)")
        self.resize(1500, 1000)
        self.setAcceptDrops(True)
        
        self.groups_data = {} 
        self.current_group_key = None
        self.current_atlas_page_idx = 0
        self.queue = queue.Queue()
        self.current_raw_groups = {}
        self.verify_results_cache = {}
        self.total_tasks = 0
        self.finished_tasks = 0
        self.processing_state = "idle"
        
        self.setup_ui()
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.check_queue)
        self.timer.start(100)

        self.cancel_event = threading.Event()
        self.rust_abort_flag = diff_tool_core.AbortFlag()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(self.main_splitter)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        
        param_group = QGroupBox("參數設置")
        param_layout = QGridLayout(param_group)
        row = 0
        
        def create_param_row(label_text, default_v, min_v, max_v, step=1, is_double=False):
            nonlocal row
            param_layout.addWidget(QLabel(label_text), row, 0)
            
            spin = QDoubleSpinBox() if is_double else QSpinBox()
            spin.setRange(min_v, max_v)
            spin.setSingleStep(step)
            spin.setValue(default_v)
            param_layout.addWidget(spin, row, 1)
            
            slider = QSlider(Qt.Orientation.Horizontal)
            scale = 100 if is_double else 1
            slider.setRange(int(min_v * scale), int(max_v * scale))
            slider.setValue(int(default_v * scale))
            
            # 設定滑桿步長
            slider.setSingleStep(int(step * scale))
            slider.setPageStep(int(step * scale))
            
            param_layout.addWidget(slider, row, 2)
            
            if is_double:
                spin.valueChanged.connect(lambda v: slider.setValue(int(round(v * scale))))
                slider.valueChanged.connect(lambda v: spin.setValue(v / scale))
            else:
                spin.valueChanged.connect(slider.setValue)
                slider.valueChanged.connect(spin.setValue)
                
            row += 1
            return spin

        self.spin_max_frag = create_param_row("參考分塊數:", 5, 1, 20, step=1)
        self.spin_small_thresh = create_param_row("小碎片(0=Auto):", 0, 0, 5000, step=50)
        self.spin_edge_margin = create_param_row("邊緣裁切(px):", 0, 0, 20, step=1)
        
        # 其餘小數滑桿，步長嚴格設定為 0.01
        self.spin_diff_thresh = create_param_row("主差異閾值(Stage1):", 0.05, 0.01, 0.20, step=0.01, is_double=True)
        self.spin_diff_thresh2 = create_param_row("副差異閾值(Stage2):", 0.10, 0.01, 0.40, step=0.01, is_double=True)
        
        param_layout.addWidget(QLabel("AI 提取模式:"), row, 0)
        self.cmb_ai_mode = QComboBox()
        self.cmb_ai_mode.addItems(["auto", "alpha", "edge", "gray", "rgb", "alpha+rgb"])
        param_layout.addWidget(self.cmb_ai_mode, row, 1, 1, 2)
        row += 1
        
        line = QWidget()
        line.setFixedHeight(1)
        line.setStyleSheet("background-color: #ccc;")
        param_layout.addWidget(line, row, 0, 1, 3)
        row += 1
        lbl_sub = QLabel("<b>底圖合併策略 (Sub-base)</b>")
        param_layout.addWidget(lbl_sub, row, 0, 1, 3)
        row += 1
        
        self.spin_safe_merge = create_param_row("安全合併閾值:", 0.30, 0.05, 0.50, step=0.01, is_double=True)
        self.spin_cond_diff = create_param_row("條件合併-擴展:", 0.50, 0.10, 0.80, step=0.01, is_double=True)
        self.spin_cond_bbox = create_param_row("條件合併-覆蓋率:", 0.60, 0.10, 1.00, step=0.01, is_double=True)
        
        self.chk_manual_review = QCheckBox("啟用分組結果預覽與手動微調 (Drag & Drop)")
        self.chk_manual_review.setChecked(True)
        param_layout.addWidget(self.chk_manual_review, row, 0, 1, 3)
        row += 1
        
        btn_layout = QHBoxLayout()
        self.btn_reprocess = QPushButton("重新 AI 分組")
        self.btn_reprocess.clicked.connect(self.on_reprocess)
        self.btn_manual_tweak = QPushButton("手動微調分組")
        self.btn_manual_tweak.clicked.connect(self.on_manual_tweak)
        self.btn_reprocess_params_only = QPushButton("直接處理")
        self.btn_reprocess_params_only.clicked.connect(self.on_reprocess_params_only)
        self.btn_abort = QPushButton("🛑 中止處理")
        self.btn_abort.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")
        self.btn_abort.setEnabled(False) 
        self.btn_abort.clicked.connect(self.on_abort)
        btn_layout.addWidget(self.btn_reprocess)
        btn_layout.addWidget(self.btn_manual_tweak)
        btn_layout.addWidget(self.btn_reprocess_params_only)
        btn_layout.addWidget(self.btn_abort)
        param_layout.addLayout(btn_layout, row, 0, 1, 3)
        
        left_layout.addWidget(param_group)
        
        left_layout.addWidget(QLabel("最終處理檔案樹"))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["組 / 檔名", "層數 / 資訊"])
        self.tree.itemSelectionChanged.connect(self.on_tree_select)
        left_layout.addWidget(self.tree)
        
        self.btn_save = QPushButton("儲存所有結果 (WebP無損+JSON)")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self.on_save)
        left_layout.addWidget(self.btn_save)
        
        self.main_splitter.addWidget(left_panel)
        
        # 右側面板保持原狀
        self.tabs = QTabWidget()
        
        self.tab_preview = QWidget()
        prev_layout = QVBoxLayout(self.tab_preview)
        self.prev_splitter = QSplitter(Qt.Orientation.Vertical)
        
        self.lbl_preview = ScalableImageLabel()
        self.prev_splitter.addWidget(self.lbl_preview)
        
        frag_group = QGroupBox("包含的分塊 (Layer Fragments):")
        frag_layout = QHBoxLayout(frag_group)
        self.frag_scroll = QScrollArea()
        self.frag_container = QWidget()
        self.frag_inner_layout = QHBoxLayout(self.frag_container)
        self.frag_inner_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.frag_scroll.setWidget(self.frag_container)
        self.frag_scroll.setWidgetResizable(True)
        frag_layout.addWidget(self.frag_scroll)
        self.prev_splitter.addWidget(frag_group)
        self.prev_splitter.setSizes([600, 200])
        prev_layout.addWidget(self.prev_splitter)
        self.tabs.addTab(self.tab_preview, "即時合成預覽")
        
        self.tab_atlas = QWidget()
        atlas_layout = QVBoxLayout(self.tab_atlas)
        atlas_ctrl_layout = QHBoxLayout()
        atlas_ctrl_layout.addWidget(QLabel("當前查看頁面:"))
        self.cmb_atlas_page = QComboBox()
        self.cmb_atlas_page.currentIndexChanged.connect(self.on_atlas_page_change)
        atlas_ctrl_layout.addWidget(self.cmb_atlas_page)
        self.chk_regions = QCheckBox("顯示分佈色塊")
        self.chk_regions.stateChanged.connect(lambda: self.on_atlas_page_change(self.cmb_atlas_page.currentIndex()))
        atlas_ctrl_layout.addWidget(self.chk_regions)
        atlas_ctrl_layout.addStretch()
        atlas_layout.addLayout(atlas_ctrl_layout)
        
        self.atlas_splitter = QSplitter(Qt.Orientation.Vertical)
        self.lbl_atlas = ScalableImageLabel()
        self.atlas_splitter.addWidget(self.lbl_atlas)
        
        self.txt_atlas_info = QTextEdit()
        self.txt_atlas_info.setReadOnly(True)
        self.atlas_splitter.addWidget(self.txt_atlas_info)
        self.atlas_splitter.setSizes([600, 200])
        atlas_layout.addWidget(self.atlas_splitter)
        self.tabs.addTab(self.tab_atlas, "Sprite Sheet (圖集)")
        
        self.tab_verify = QWidget()
        verify_layout = QVBoxLayout(self.tab_verify)
        self.verify_tree = QTreeWidget()
        self.verify_tree.setHeaderLabels(["檔名", "狀態", "誤差像素 (佔比)", "最大通道差 [R,G,B,A]", "平均誤差 (MAE)", "備註"])
        self.verify_tree.itemDoubleClicked.connect(self.on_verify_double_click)
        verify_layout.addWidget(self.verify_tree)
        self.tabs.addTab(self.tab_verify, "驗證報告")
        
        self.tab_json = QWidget()
        json_layout = QVBoxLayout(self.tab_json)
        self.txt_json = QTextEdit()
        json_layout.addWidget(self.txt_json)
        self.tabs.addTab(self.tab_json, "JSON")
        
        self.main_splitter.addWidget(self.tabs)
        self.main_splitter.setSizes([400, 1100])
        
        self.statusBar()
        self.lbl_status = QLabel("請拖入檔案...")
        self.statusBar().addWidget(self.lbl_status)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.statusBar().addPermanentWidget(self.progress)

    def get_config(self):
        return {
            "max_fragments": self.spin_max_frag.value(), 
            "small_threshold": self.spin_small_thresh.value(), 
            "edge_margin": self.spin_edge_margin.value(),
            "safe_merge_diff": self.spin_safe_merge.value(),
            "cond_diff_limit": self.spin_cond_diff.value(),
            "cond_bbox_limit": self.spin_cond_bbox.value(),
            "diff_threshold": self.spin_diff_thresh.value() 
        }

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            
    def dropEvent(self, event):
        urls = event.mimeData().urls()
        files = [u.toLocalFile() for u in urls if u.toLocalFile().lower().endswith(('.png', '.jpg', '.webp', '.bmp'))]
        if not files: return
        
        threshold1 = self.spin_diff_thresh.value()
        threshold2 = self.spin_diff_thresh2.value()
        ai_mode = self.cmb_ai_mode.currentText()
        
        self.lbl_status.setText(f"正在分析圖片並自動分組 (模式: {ai_mode})...")
        self.set_progress_mode('determinate')
        self.progress.setValue(0)
        self.processing_state = "grouping"
        
        threading.Thread(target=self.run_auto_grouping, args=(files, threshold1, threshold2, ai_mode), daemon=True).start()

    def set_progress_mode(self, mode):
        if mode == 'indeterminate':
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)

    def run_auto_grouping(self, files, threshold1, threshold2, ai_mode):
        try:
            ai_threshold1 = max(0.6, 1.0 - threshold1)
            ai_threshold2 = max(0.6, 1.0 - threshold2)
            
            def progress_cb(current, total, phase):
                self.queue.put(("group_progress", current, total, phase))

            grouper = SmartGrouper()
            final_raw_groups = grouper.group_files(
                file_paths=files, 
                threshold1=ai_threshold1, 
                threshold2=ai_threshold2, 
                mode=ai_mode, 
                progress_callback=progress_cb
            )
            
            sorted_groups = {}
            for k in sorted(final_raw_groups.keys()):
                sorted_groups[k] = sorted(final_raw_groups[k])
                
            self.queue.put(("group_finish", sorted_groups))
            
        except Exception as e:
            print(f"Grouping error: {e}")
            self.queue.put(("group_error", str(e)))

    def finish_grouping(self, raw_groups):
        group_count = len(raw_groups)
        file_count = sum(len(v) for v in raw_groups.values())
        
        self.current_raw_groups = raw_groups
        self.set_progress_mode('determinate')
        self.progress.setValue(0)
        
        if self.chk_manual_review.isChecked():
            self.lbl_status.setText(f"AI 分組完成！等待手動審查 ({file_count} 檔 / {group_count} 組)")
            self.processing_state = "reviewing"
            
            review_win = ReviewWindow(self, self.current_raw_groups, self)
            review_win.exec()
        else:
            self.lbl_status.setText(f"AI 分組完成，直接開始處理 ({file_count} 檔 / {group_count} 組)")
            self.start_processing()

    def on_reprocess(self):
        if not self.current_raw_groups:
            QMessageBox.information(self, "提示", "沒有可處理的檔案，請先拖入檔案。")
            return
        
        all_files = []
        for file_list in self.current_raw_groups.values():
            all_files.extend(file_list)
        if not all_files: return

        new_threshold1 = self.spin_diff_thresh.value()
        new_threshold2 = self.spin_diff_thresh2.value()
        ai_mode = self.cmb_ai_mode.currentText()
        
        self.lbl_status.setText(f"重新分組中 (模式: {ai_mode} | 閾值1: {new_threshold1:.2f} | 閾值2: {new_threshold2:.2f})...")
        self.set_progress_mode('determinate')
        self.progress.setValue(0)
        self.processing_state = "grouping"
        self.tree.clear()
        self.verify_tree.clear()
        
        threading.Thread(target=self.run_auto_grouping, args=(all_files, new_threshold1, new_threshold2, ai_mode), daemon=True).start()

    def on_reprocess_params_only(self):
        if not self.current_raw_groups:
            QMessageBox.information(self, "提示", "沒有可處理的分組，請先拖入檔案。")
            return
        self.lbl_status.setText("跳過 AI 分組，直接應用參數合併提取...")
        self.start_processing()

    def on_manual_tweak(self):
        if not self.current_raw_groups:
            QMessageBox.information(self, "提示", "沒有可處理的分組，請先拖入檔案。")
            return
            
        self.lbl_status.setText("等待手動審查與微調...")
        self.processing_state = "reviewing"
        
        # 呼叫已經做好的拖曳視窗，並傳入「當前的分組狀態」
        review_win = ReviewWindow(self, self.current_raw_groups, self)
        review_win.exec()

    def on_abort(self):
        reply = QMessageBox.question(self, "確認中止", "確定要中止當前的處理任務嗎？", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            self.lbl_status.setText("正在強制中止所有任務，這通常會瞬間完成...")
            self.btn_abort.setEnabled(False)
            
            # ★ 雙管齊下：同時觸發 Python 與 Rust 的中斷信號
            self.cancel_event.set()
            self.rust_abort_flag.set() 

    def start_processing(self):
        config = self.get_config()
        self.tree.clear()
        self.verify_tree.clear()
        self.cancel_event.clear()
        self.rust_abort_flag.clear()
        self.verify_results_cache = {}
        self.groups_data = {}
        self.btn_save.setEnabled(False)
        self.btn_reprocess.setEnabled(False) 
        self.btn_manual_tweak.setEnabled(False)
        self.btn_reprocess_params_only.setEnabled(False)
        self.btn_abort.setEnabled(True)
        
        raw_groups = self.current_raw_groups
        self.total_tasks = len(raw_groups)
        self.finished_tasks = 0
        self.processing_state = "processing"
        
        self.set_progress_mode('determinate')
        self.progress.setMaximum(self.total_tasks)
        self.progress.setValue(0)
        self.lbl_status.setText(f"正在提取差分與合併 ({self.total_tasks} 組)...")
        
        # 多執行緒處理
        max_workers = max(1, os.cpu_count() or 4)
        self.group_executor = ThreadPoolExecutor(max_workers=max_workers)
        
        for g_name, g_files in raw_groups.items():
            g_files_sorted = sorted(g_files)
            
            future = self.group_executor.submit(
                Processor.process_group_thread, 
                g_name, 
                g_files_sorted, 
                self.queue,
                config,
                self.cancel_event,
                self.rust_abort_flag
            )
            future.add_done_callback(self.on_group_done)

    def on_group_done(self, future):
        try:
            future.result()
        except Exception as e:
            self.queue.put(("error", "Thread Error", str(e)))

    def check_queue(self):
        try:
            while not self.queue.empty():
                msg = self.queue.get_nowait()
                msg_type = msg[0]
                
                if msg_type == "group_progress":
                    if self.processing_state == "grouping":
                        current, total, phase = msg[1], msg[2], msg[3]
                        if str(phase).startswith("extracting"):
                            self.set_progress_mode('determinate')
                            self.progress.setMaximum(total)
                            self.progress.setValue(current)
                            mode_str = phase.split(" ")[1] if " " in phase else ""
                            self.lbl_status.setText(f"AI 特徵提取中 {mode_str} ({current}/{total})...")
                        elif str(phase).startswith("clustering"):
                            self.set_progress_mode('indeterminate')
                            self.lbl_status.setText("正在進行矩陣聚類分析...")
                            
                elif msg_type == "group_finish":
                    self.finish_grouping(msg[1])
                
                elif msg_type == "group_error":
                    self.lbl_status.setText(f"分組錯誤: {msg[1]}")
                    self.set_progress_mode('determinate')

                elif msg_type == "done":
                    g_name, data = msg[1], msg[2]
                    self.groups_data[g_name] = data
                    
                    g_node = QTreeWidgetItem(self.tree, [f"Group: {g_name}", ""])
                    g_node.setExpanded(True)
                    for f in data['files']:
                        fname = os.path.basename(f)
                        res = data['mapping'].get(fname)
                        if res['type'] == 'base': info = "[New Base]"
                        else:
                            base_ref = res['base']
                            short_base = base_ref[-7:] if len(base_ref)>7 else base_ref
                            info = f"-> {short_base} | L: {len(res['layers'])}"
                            
                        item = QTreeWidgetItem(g_node, [fname, info])
                        item.setData(0, Qt.ItemDataRole.UserRole, (fname, g_name))
                    
                    self.lbl_status.setText(f"正在驗證組: {g_name} ...")
                    raw_files = self.current_raw_groups[g_name]
                    threading.Thread(target=VerificationEngine.verify_group, args=(g_name, data, raw_files, self.queue), daemon=True).start()

                elif msg_type == "verify_done":
                    g_name, results = msg[1], msg[2]
                    for res in results:
                        status_text = "✅ 通過" if res['passed'] else "❌ 失敗"
                        max_rgba_str = str(res['max_rgba']) if not res['passed'] else "-"
                        
                        item = QTreeWidgetItem(self.verify_tree, [
                            res['filename'], status_text,
                            f"{res['diff_count']} ({res['diff_percent']:.2f}%)" if not res['passed'] else "0",
                            max_rgba_str, f"{res['mae']:.4f}" if not res['passed'] else "0.0", res['msg']
                        ])
                        if res['passed']:
                            item.setForeground(0, QColor("green"))
                            item.setForeground(1, QColor("green"))
                        else:
                            item.setForeground(0, QColor("red"))
                            item.setForeground(1, QColor("red"))
                            
                        self.verify_results_cache[id(item)] = res
                    
                    self.finished_tasks += 1
                    self.set_progress_mode('determinate')
                    self.progress.setMaximum(self.total_tasks)
                    self.progress.setValue(self.finished_tasks)
                    
                    if self.finished_tasks >= self.total_tasks:
                        self.processing_state = "idle"
                        self.lbl_status.setText("處理與驗證全部完成")
                        self.btn_save.setEnabled(True)
                        self.btn_reprocess.setEnabled(True)
                        self.btn_manual_tweak.setEnabled(True)
                        self.btn_reprocess_params_only.setEnabled(True)
                    else:
                        self.lbl_status.setText(f"處理中... ({self.finished_tasks}/{self.total_tasks})")

                elif msg_type == "save_progress":
                    self.processing_state = "saving"
                    done, total = msg[1], msg[2]
                    self.set_progress_mode('determinate')
                    self.progress.setMaximum(total)
                    self.progress.setValue(done)
                    self.lbl_status.setText(f"正在儲存圖片... ({done}/{total})")

                elif msg_type == "save_complete":
                    self.processing_state = "idle"
                    self.lbl_status.setText("儲存完成")
                    self.btn_save.setEnabled(True)
                    QMessageBox.information(self, "儲存成功", msg[1])

                elif msg_type == "save_error":
                    self.processing_state = "idle"
                    self.lbl_status.setText("儲存失敗")
                    self.btn_save.setEnabled(True)
                    QMessageBox.critical(self, "儲存失敗", msg[1])
                
                elif msg_type == "error" or msg_type == "verify_error":
                    if "Aborted" in str(msg):
                        self.lbl_status.setText("處理已由使用者中止。請調低「安全合併閾值」後重試。")
                    else:
                        print(f"Error: {msg}")
                    
                    self.finished_tasks += 1
                    
                    if self.finished_tasks >= self.total_tasks:
                        self.processing_state = "idle"
                        self.btn_save.setEnabled(len(self.groups_data) > 0)
                        self.btn_reprocess.setEnabled(True)
                        self.btn_manual_tweak.setEnabled(True)
                        self.btn_reprocess_params_only.setEnabled(True)
                        self.btn_abort.setEnabled(False)
                    
        except queue.Empty:
            pass

    def on_save(self):
        if not self.groups_data: return
        target_dir = QFileDialog.getExistingDirectory(self, "選擇儲存資料夾")
        if not target_dir: return
        self.btn_save.setEnabled(False)
        self.lbl_status.setText("準備儲存...")
        threading.Thread(target=self.threaded_save, args=(target_dir,), daemon=True).start()

    def threaded_save(self, target_dir):
        try:
            json_path = os.path.join(target_dir, "data.json")
            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        final_data = json.load(f)
                        if "atlasRefs" not in final_data: final_data = None 
                except: final_data = None
            else: final_data = None

            if final_data is None:
                final_data = {
                    "version": "2.0",
                    "types": {"assets": ["atlasRefIdx", "x", "y", "w", "h", "rotated"], "files": ["baseRefIdx", "layers"], "layers": ["assetKey", "x", "y"]},
                    "atlasRefs": [], "baseRefs": [], "assets": {}, "files": {}
                }
            
            base_ref_map = {name: i for i, name in enumerate(final_data["baseRefs"])}
            atlas_ref_map = {name: i for i, name in enumerate(final_data["atlasRefs"])}
            current_session_atlas_map = {} 
            save_tasks = []

            for g_name, data in self.groups_data.items():
                for b_name, b_img in data['base_map'].items():
                    if b_name not in base_ref_map:
                        base_ref_map[b_name] = len(final_data["baseRefs"])
                        final_data["baseRefs"].append(b_name)
                    save_path = os.path.join(target_dir, b_name)
                    save_tasks.append((b_img, save_path))

            for g_name, data in self.groups_data.items():
                for idx, atlas in enumerate(data['atlases']):
                    if atlas.getbbox() is None: continue
                    atlas_name = f"Atlas_{g_name}_{idx}.webp"
                    if atlas_name not in atlas_ref_map:
                        atlas_ref_map[atlas_name] = len(final_data["atlasRefs"])
                        final_data["atlasRefs"].append(atlas_name)
                    global_idx = atlas_ref_map[atlas_name]
                    current_session_atlas_map[(g_name, idx)] = global_idx
                    save_path = os.path.join(target_dir, atlas_name)
                    save_tasks.append((atlas, save_path))

            total_images = len(save_tasks)
            completed = 0
            def save_single_image(args):
                img, path = args
                img.save(path, format="WEBP", lossless=True, method=6, quality=100)
                return 1

            self.queue.put(("save_progress", 0, total_images))
            with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
                for _ in executor.map(save_single_image, save_tasks):
                    completed += 1
                    self.queue.put(("save_progress", completed, total_images))

            for g_name, data in self.groups_data.items():
                mgr = data['mgr']
                for uid, meta in mgr.asset_meta.items():
                    local_atlas_idx = meta['atlas_index']
                    global_idx = current_session_atlas_map.get((g_name, local_atlas_idx), -1)
                    if global_idx == -1: continue
                    is_rotated = 1 if meta.get('rotated', False) else 0
                    final_data["assets"][uid] = [global_idx, meta['atlas_x'], meta['atlas_y'], meta['w'], meta['h'], is_rotated]

            for g_name, data in self.groups_data.items():
                for fname, info in data['mapping'].items():
                    if info['type'] == 'derived':
                        base_name = info['base']
                        base_idx = base_ref_map.get(base_name, -1)
                        if base_idx == -1: continue
                        compact_layers = []
                        for layer in info['layers']:
                            if layer['asset_id'] in final_data["assets"]:
                                compact_layers.append([layer['asset_id'], layer['x'], layer['y']])
                        final_data["files"][fname] = [base_idx, compact_layers]

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, separators=(',', ':'), ensure_ascii=False)
            
            msg = f"數據已合併至 data.json\n目前總計:\nAtlas: {len(final_data['atlasRefs'])}\nBase: {len(final_data['baseRefs'])}\nFiles: {len(final_data['files'])}"
            self.queue.put(("save_complete", msg))
        except Exception as e:
            self.queue.put(("save_error", str(e)))

    def on_verify_double_click(self, item, column):
        stats = self.verify_results_cache.get(id(item))
        if stats:
            dialog = DiffDetailDialog(stats, self)
            dialog.exec()

    def on_tree_select(self):
        sel = self.tree.selectedItems()
        if not sel: return
        item = sel[0]
        
        user_data = item.data(0, Qt.ItemDataRole.UserRole)
        fname, group_key = user_data if user_data else (None, None)
        
        if not group_key and item.text(0).startswith("Group: "):
            group_key = item.text(0).split(": ")[1]
            fname = None
            
        if not group_key or group_key not in self.groups_data: return
        
        self.current_group_key = group_key
        g_data = self.groups_data[group_key]
        atlases = g_data.get('atlases', [])
        
        self.cmb_atlas_page.clear()
        self.cmb_atlas_page.addItems([f"Page {i}" for i in range(len(atlases))])
        
        target_page = 0
        file_data = None
        if fname:
            file_data = g_data['mapping'].get(fname)
            if file_data and file_data['type'] == 'derived' and file_data['layers']:
                first_uid = file_data['layers'][0]['asset_id']
                meta = g_data['mgr'].asset_meta.get(first_uid)
                if meta: target_page = meta.get('atlas_index', 0)
                
        if len(atlases) > 0:
            target_page = target_page if target_page < len(atlases) else 0
            self.cmb_atlas_page.setCurrentIndex(target_page)
            self.current_atlas_page_idx = target_page
        else:
            self.current_atlas_page_idx = 0
            
        if fname:
            self.txt_json.setPlainText(json.dumps({fname: file_data}, indent=2))
            self.render_atlas_view(fname, file_data)
            self.render_preview_view(fname, file_data, g_data)
        else:
            self.txt_json.setPlainText(json.dumps(g_data['mapping'], indent=2))
            self.render_atlas_view(None, None)
            self.lbl_preview.clear()

    def on_atlas_page_change(self, idx):
        if idx == -1: return
        self.current_atlas_page_idx = self.cmb_atlas_page.currentIndex()
        sel = self.tree.selectedItems()
        if sel:
            user_data = sel[0].data(0, Qt.ItemDataRole.UserRole)
            if user_data:
                fname, _ = user_data
                g_data = self.groups_data[self.current_group_key]
                file_data = g_data['mapping'].get(fname) if fname else None
                self.render_atlas_view(fname, file_data)
            else:
                self.render_atlas_view(None, None)

    def render_atlas_view(self, fname, data):
        if not self.current_group_key: return
        g_data = self.groups_data[self.current_group_key]
        mgr = g_data['mgr']
        page_idx = self.current_atlas_page_idx
        
        if page_idx >= len(g_data['atlases']): 
            self.lbl_atlas.clear()
            return
            
        raw_atlas = g_data['atlases'][page_idx]
        atlas_w, atlas_h = raw_atlas.size
        
        assets_on_page = []
        used_area = 0
        for uid, meta in mgr.asset_meta.items():
            if meta.get('atlas_index') == page_idx:
                assets_on_page.append((uid, meta))
                used_area += meta['w'] * meta['h']
        
        efficiency = (used_area / (atlas_w * atlas_h) * 100) if atlas_w * atlas_h > 0 else 0
        
        show_regions = self.chk_regions.isChecked()
        
        if show_regions:
            vis_img = Image.new("RGBA", (atlas_w, atlas_h), (30, 30, 30, 255))
            draw = ImageDraw.Draw(vis_img)
            for uid, meta in assets_on_page:
                ax, ay = meta['atlas_x'], meta['atlas_y']
                is_rot = meta.get('rotated', False)
                draw_w = meta['h'] if is_rot else meta['w']
                draw_h = meta['w'] if is_rot else meta['h']
                random.seed(uid)
                color = (random.randint(50, 180), random.randint(50, 180), random.randint(50, 180), 255)
                draw.rectangle([ax, ay, ax+draw_w-1, ay+draw_h-1], fill=color, outline="white")
                try:
                    seg = raw_atlas.crop((ax, ay, ax+draw_w, ay+draw_h))
                    vis_img.paste(seg, (ax, ay), seg)
                except: pass
            random.seed()
        else:
            vis_img = raw_atlas.copy()

        info_lines = [f"Page {page_idx} | Size: {atlas_w}x{atlas_h} | Eff: {efficiency:.2f}% | Items: {len(assets_on_page)}", "-" * 60]
        
        if data and data['type'] == 'derived':
            info_lines.append(f"Current File: {fname}")
            draw_highlight = ImageDraw.Draw(vis_img)
            for i, layer in enumerate(data['layers']):
                uid = layer['asset_id']
                meta = mgr.asset_meta.get(uid, {})
                if meta.get('atlas_index') == page_idx:
                    ax, ay = meta.get('atlas_x'), meta.get('atlas_y')
                    draw_w = meta['h'] if meta.get('rotated') else meta['w']
                    draw_h = meta['w'] if meta.get('rotated') else meta['h']
                    draw_highlight.rectangle([ax, ay, ax+draw_w, ay+draw_h], outline="#00ff00", width=3)
                    rot_str = " (R)" if meta.get('rotated') else ""
                    info_lines.append(f"L{i}: Pos({ax},{ay}) Size({draw_w}x{draw_h}){rot_str}")

        pixmap = pil2pixmap(vis_img)
        self.lbl_atlas.setPixmap(pixmap)
        self.txt_atlas_info.setPlainText("\n".join(info_lines))

    def render_preview_view(self, fname, data, g_data):
        while self.frag_inner_layout.count():
            child = self.frag_inner_layout.takeAt(0)
            if child.widget(): child.widget().deleteLater()
            
        base_map = g_data.get('base_map')
        if data['type'] == 'base':
            if fname in base_map:
                self.lbl_preview.setPixmap(pil2pixmap(base_map[fname]))
            return
            
        base_img = base_map.get(data['base'])
        if not base_img: return
        
        final_img = base_img.copy()
        draw = ImageDraw.Draw(final_img)
        
        for i, layer in enumerate(data['layers']):
            uid = layer['asset_id']
            img = g_data['mgr'].assets[uid]
            x, y = layer['x'], layer['y']
            final_img.paste(img, (x, y), img)
            draw.rectangle([x, y, x+img.width, y+img.height], outline="red", width=2)
            
            f_box = QGroupBox(f"L{i+1} ({x},{y})")
            f_layout = QVBoxLayout(f_box)
            f_lbl = QLabel()
            d_img = img.copy()
            d_img.thumbnail((100, 100), Image.Resampling.LANCZOS)
            f_lbl.setPixmap(pil2pixmap(d_img))
            f_layout.addWidget(f_lbl)
            self.frag_inner_layout.addWidget(f_box)
            
        self.frag_inner_layout.addStretch()
        self.lbl_preview.setPixmap(pil2pixmap(final_img))

def launch_app():
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = AdvancedDiffTool()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    launch_app()
