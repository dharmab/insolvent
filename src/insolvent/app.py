"""Insolvent Image Editor: erase content and caption bars, and crop images."""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QIcon,
    QImage,
    QInputDevice,
    QKeySequence,
    QLinearGradient,
    QNativeGestureEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QSlider,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from insolvent import caption_bar, inpaint

APP_NAME = "Insolvent Image Editor"
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"
MASK_COLOR = QColor(255, 40, 40, 140)
BRUSH_HIGHLIGHT_COLOR = QColor(255, 255, 255, 110)
CROP_SHADE_COLOR = QColor(0, 0, 0, 140)
CROP_GUIDE_COLOR = QColor(255, 255, 255, 160)
# Crop frame sizes in screen pixels, constant at every zoom level.
CROP_HANDLE_LENGTH = 18
CROP_HIT_DISTANCE = 8
CROP_CURSORS = {
    frozenset({"left", "top"}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({"right", "bottom"}): Qt.CursorShape.SizeFDiagCursor,
    frozenset({"right", "top"}): Qt.CursorShape.SizeBDiagCursor,
    frozenset({"left", "bottom"}): Qt.CursorShape.SizeBDiagCursor,
    frozenset({"left"}): Qt.CursorShape.SizeHorCursor,
    frozenset({"right"}): Qt.CursorShape.SizeHorCursor,
    frozenset({"top"}): Qt.CursorShape.SizeVerCursor,
    frozenset({"bottom"}): Qt.CursorShape.SizeVerCursor,
    frozenset({"move"}): Qt.CursorShape.SizeAllCursor,
}
UNDO_LIMIT = 30
# Brush diameter in screen pixels at the zoom level set when an image is opened.
DEFAULT_BRUSH_SCREEN_SIZE = 30
# Zoom factor per unit of wheel delta. A mouse wheel notch is 120 units, about 1.2x.
WHEEL_ZOOM_BASE = 1.0015
ZOOM_STEP = 1.25
MIN_ZOOM = 0.01
MAX_ZOOM = 32.0


def qimage_to_rgba(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = image.width(), image.height()
    buf = np.frombuffer(image.constBits(), np.uint8, count=image.sizeInBytes())
    return buf.reshape(h, image.bytesPerLine())[:, : w * 4].reshape(h, w, 4).copy()


def rgba_to_qimage(rgba: np.ndarray) -> QImage:
    h, w, _ = rgba.shape
    data = np.ascontiguousarray(rgba)
    return QImage(data.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


class Worker(QObject):
    """Runs an image operation off the UI thread. The result is an image or None."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, operation: Callable[[], np.ndarray | None]):
        super().__init__()
        self.operation = operation

    def run(self):
        try:
            self.finished.emit(self.operation())
        except Exception as exc:  # noqa: BLE001 - report any error in the UI
            self.failed.emit(str(exc))


class Canvas(QGraphicsView):
    """Shows the image and a mask overlay. Left drag paints the mask, right drag erases.

    In crop mode, a crop frame with rule-of-thirds guides is shown instead. Dragging
    an edge or corner resizes the frame, dragging inside moves it, and dragging
    outside draws a new frame. Double-clicking inside the frame confirms the crop.
    """

    maskChanged = Signal()
    cropConfirmed = Signal()

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # zoom() keeps the point under the cursor fixed itself. AnchorUnderMouse
        # reads the position stored by QGraphicsView.mouseMoveEvent, which
        # Canvas.mouseMoveEvent does not call.
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self._apply_background()
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self.image_item = QGraphicsPixmapItem()
        self.mask_item = QGraphicsPixmapItem()
        self.scene().addItem(self.image_item)
        self.scene().addItem(self.mask_item)
        self.mask_image: QImage | None = None
        self.enabled = True
        self._stroke_mode = None  # "paint", "erase", "pan", or None
        self._last_point: QPointF | None = None
        self._pan_start = None

        # The brush outline is drawn in drawForeground at the current cursor
        # position, so it follows the cursor during zoom and pan.
        self._outline_visible = False
        self._brush_size = 30

        # Crop frame in image pixels. During a drag, _crop_drag contains the
        # dragged edges, the frame at the start of the drag, and the start point.
        self.crop_mode = False
        self._crop_rect = QRectF()
        self._crop_drag: tuple[frozenset[str], QRectF, QPointF] | None = None
        self._crop_rect_before_drag = QRectF()

    def _apply_background(self):
        # Match the system window background, which follows light and dark mode.
        window = self.palette().color(QPalette.ColorRole.Window)
        self.setBackgroundBrush(window.darker(108))

    def changeEvent(self, event):
        if event.type() == QEvent.Type.PaletteChange:
            self._apply_background()
        super().changeEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.mask_image is None:
            painter = QPainter(self.viewport())
            color = self.palette().color(QPalette.ColorRole.PlaceholderText)
            painter.setPen(color)
            font = painter.font()
            font.setPointSize(15)
            painter.setFont(font)
            painter.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Drop an image here, or choose File > Open.",
            )
            painter.end()

    def fit(self):
        self.fitInView(self.image_item, Qt.AspectRatioMode.KeepAspectRatio)

    def actual_size(self):
        self.resetTransform()

    @property
    def brush_size(self) -> int:
        return self._brush_size

    @brush_size.setter
    def brush_size(self, value: int):
        self._brush_size = value
        self.viewport().update()

    def _show_outline(self, visible: bool):
        self._outline_visible = visible
        self.viewport().update()

    def scrollContentsBy(self, dx: int, dy: int):
        # Scrolling moves the viewport pixels, including the brush outline.
        # Repaint the whole viewport so the outline is drawn at the cursor.
        super().scrollContentsBy(dx, dy)
        self.viewport().update()

    def _draw_outline(self, painter: QPainter):
        has_image = self.mask_image is not None
        is_painting = not self.crop_mode
        if not (self._outline_visible and has_image and is_painting):
            return
        center = QPointF(self.viewport().mapFromGlobal(QCursor.pos()))
        radius = self._brush_size / 2 * self.transform().m11()
        painter.save()
        painter.resetTransform()
        # A translucent filled circle with no edge covers the pixels the brush
        # paints. Difference mode lightens dark pixels and darkens light ones,
        # so the circle shows on any image.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Difference)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(BRUSH_HIGHLIGHT_COLOR)
        painter.drawEllipse(center, radius, radius)
        painter.restore()

    def set_crop_mode(self, enabled: bool):
        self.crop_mode = enabled
        self.mask_item.setVisible(not enabled)
        self._show_outline(False)
        self._reset_crop_rect()
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)

    def _reset_crop_rect(self):
        """Set the crop frame to the full image in crop mode, or clear it."""
        if self.crop_mode:
            self._set_crop_rect(self.image_item.boundingRect())
        else:
            self._set_crop_rect(QRectF())

    def crop_rect(self) -> QRect | None:
        """Return the selected crop rectangle in image pixels, or None if empty."""
        image_rect = self.image_item.boundingRect()
        rect = self._crop_rect.intersected(image_rect).toAlignedRect()
        rect = rect.intersected(image_rect.toRect())
        if rect.isEmpty():
            return None
        return rect

    def _set_crop_rect(self, rect: QRectF):
        self._crop_rect = rect
        self.viewport().update()

    def _crop_point(self, event) -> QPointF:
        """Map the event position to the scene, clamped to the image bounds."""
        point = self.mapToScene(event.position().toPoint())
        bounds = self.image_item.boundingRect()
        x = min(max(point.x(), bounds.left()), bounds.right())
        y = min(max(point.y(), bounds.top()), bounds.bottom())
        return QPointF(round(x), round(y))

    def _crop_hit(self, position: QPointF) -> frozenset[str] | None:
        """Return the frame edges at a viewport position.

        The result is {"move"} inside the frame and None outside it.
        """
        if self._crop_rect.isEmpty():
            return None
        frame = self.viewportTransform().mapRect(self._crop_rect)
        x, y = position.x(), position.y()
        d = CROP_HIT_DISTANCE
        is_within_x = frame.left() - d <= x <= frame.right() + d
        is_within_y = frame.top() - d <= y <= frame.bottom() + d
        edges = set()
        if is_within_y:
            if abs(x - frame.left()) <= d:
                edges.add("left")
            elif abs(x - frame.right()) <= d:
                edges.add("right")
        if is_within_x:
            if abs(y - frame.top()) <= d:
                edges.add("top")
            elif abs(y - frame.bottom()) <= d:
                edges.add("bottom")
        if edges:
            return frozenset(edges)
        if frame.contains(position):
            return frozenset({"move"})
        return None

    def _update_crop_cursor(self, position: QPointF):
        hit = self._crop_hit(position)
        cursor = CROP_CURSORS.get(hit, Qt.CursorShape.CrossCursor)
        self.viewport().setCursor(cursor)

    def _start_crop_drag(self, event):
        self._crop_rect_before_drag = QRectF(self._crop_rect)
        hit = self._crop_hit(event.position())
        if hit is None:
            # Draw a new frame from the press point.
            point = self._crop_point(event)
            self._crop_drag = (
                frozenset({"right", "bottom"}),
                QRectF(point, point),
                point,
            )
        else:
            point = self.mapToScene(event.position().toPoint())
            self._crop_drag = (hit, QRectF(self._crop_rect), point)

    def _drag_crop(self, event):
        assert self._crop_drag is not None
        edges, start_rect, start_point = self._crop_drag
        bounds = self.image_item.boundingRect()
        point = self.mapToScene(event.position().toPoint())
        dx = round(point.x() - start_point.x())
        dy = round(point.y() - start_point.y())
        if "move" in edges:
            # Keep the frame size and stop the frame at the image edges.
            left = min(
                max(start_rect.left() + dx, bounds.left()),
                bounds.right() - start_rect.width(),
            )
            top = min(
                max(start_rect.top() + dy, bounds.top()),
                bounds.bottom() - start_rect.height(),
            )
            rect = QRectF(left, top, start_rect.width(), start_rect.height())
        else:
            rect = QRectF(start_rect)
            if "left" in edges:
                rect.setLeft(start_rect.left() + dx)
            if "right" in edges:
                rect.setRight(start_rect.right() + dx)
            if "top" in edges:
                rect.setTop(start_rect.top() + dy)
            if "bottom" in edges:
                rect.setBottom(start_rect.bottom() + dy)
            # Dragging an edge past the opposite edge flips the frame.
            rect = rect.normalized().intersected(bounds)
        self._set_crop_rect(rect)

    def _finish_crop_drag(self):
        self._crop_drag = None
        if self._crop_rect.isEmpty():
            # A click outside the frame without a drag keeps the previous frame.
            self._set_crop_rect(self._crop_rect_before_drag)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        self._draw_outline(painter)
        has_frame = self.crop_mode and not self._crop_rect.isEmpty()
        if not has_frame:
            return
        transform = self.viewportTransform()
        image = transform.mapRect(self.image_item.boundingRect())
        frame = transform.mapRect(self._crop_rect)
        painter.save()
        # Draw in viewport pixels so line widths and handle sizes don't scale with zoom.
        painter.resetTransform()

        shade = QPainterPath()
        shade.addRect(image)
        shade.addRect(frame)
        painter.fillPath(shade, CROP_SHADE_COLOR)

        painter.setPen(QPen(CROP_GUIDE_COLOR, 1))
        for third in (1, 2):
            x = frame.left() + frame.width() * third / 3
            y = frame.top() + frame.height() * third / 3
            painter.drawLine(QPointF(x, frame.top()), QPointF(x, frame.bottom()))
            painter.drawLine(QPointF(frame.left(), y), QPointF(frame.right(), y))

        painter.setPen(QPen(QColor(0, 0, 0, 120), 3))
        painter.drawRect(frame)
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.drawRect(frame)

        length = min(CROP_HANDLE_LENGTH, frame.width() / 2, frame.height() / 2)
        handle_pen = QPen(
            Qt.GlobalColor.white,
            4,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.SquareCap,
            Qt.PenJoinStyle.MiterJoin,
        )
        painter.setPen(handle_pen)
        corners = (
            (frame.topLeft(), 1, 1),
            (frame.topRight(), -1, 1),
            (frame.bottomLeft(), 1, -1),
            (frame.bottomRight(), -1, -1),
        )
        for corner, sx, sy in corners:
            handle = QPolygonF(
                [
                    corner + QPointF(sx * length, 0),
                    corner,
                    corner + QPointF(0, sy * length),
                ]
            )
            painter.drawPolyline(handle)
        painter.restore()

    def set_image(self, image: QImage, reset_view: bool):
        self.image_item.setPixmap(QPixmap.fromImage(image))
        self.mask_image = QImage(
            image.size(), QImage.Format.Format_ARGB32_Premultiplied
        )
        self.mask_image.fill(Qt.GlobalColor.transparent)
        self._refresh_mask()
        self.scene().setSceneRect(QRectF(image.rect()))
        self._reset_crop_rect()
        if reset_view:
            self.resetTransform()
            self.fitInView(self.image_item, Qt.AspectRatioMode.KeepAspectRatio)

    def clear_image(self):
        """Remove the image and mask, and show the placeholder text."""
        self.image_item.setPixmap(QPixmap())
        self.mask_item.setPixmap(QPixmap())
        self.mask_image = None
        self.scene().setSceneRect(QRectF())
        self._reset_crop_rect()
        self.resetTransform()
        self.viewport().update()
        self.maskChanged.emit()

    def clear_mask(self):
        if self.mask_image is not None:
            self.mask_image.fill(Qt.GlobalColor.transparent)
            self._refresh_mask()

    def mask_array(self) -> np.ndarray:
        """Return the mask as uint8 HxW, 255 where the user painted."""
        assert self.mask_image is not None
        rgba = qimage_to_rgba(self.mask_image)
        return np.where(rgba[..., 3] > 0, 255, 0).astype(np.uint8)

    def has_mask(self) -> bool:
        return self.mask_image is not None and bool(self.mask_array().any())

    def _refresh_mask(self):
        assert self.mask_image is not None
        self.mask_item.setPixmap(QPixmap.fromImage(self.mask_image))
        self.maskChanged.emit()

    def _draw(self, start: QPointF, end: QPointF):
        assert self.mask_image is not None
        painter = QPainter(self.mask_image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self._stroke_mode == "erase":
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        else:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        pen = QPen(
            MASK_COLOR, self.brush_size, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap
        )
        painter.setPen(pen)
        if start == end:
            # Qt draws nothing for a zero-length line, so a click draws a dot.
            radius = self.brush_size / 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(MASK_COLOR)
            painter.drawEllipse(end, radius, radius)
        else:
            painter.drawLine(start, end)
        painter.end()
        self._refresh_mask()

    def mousePressEvent(self, event):
        button = event.button()
        is_pan = button == Qt.MouseButton.MiddleButton
        has_image = self.mask_image is not None
        if is_pan:
            self._stroke_mode = "pan"
            self._pan_start = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            self._show_outline(False)
            return
        if not (has_image and self.enabled):
            return
        is_left = button == Qt.MouseButton.LeftButton
        if self.crop_mode:
            if is_left:
                self._stroke_mode = "crop"
                self._start_crop_drag(event)
            return
        if is_left:
            self._stroke_mode = "paint"
        elif button == Qt.MouseButton.RightButton:
            self._stroke_mode = "erase"
        else:
            return
        point = self.mapToScene(event.position().toPoint())
        self._last_point = point
        self._draw(point, point)

    def mouseMoveEvent(self, event):
        if self._stroke_mode == "pan":
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            return
        if self._stroke_mode == "crop":
            self._drag_crop(event)
            return
        if self.crop_mode:
            self._update_crop_cursor(event.position())
            return
        point = self.mapToScene(event.position().toPoint())
        self._show_outline(True)
        is_stroking = self._stroke_mode in ("paint", "erase")
        if is_stroking and self._last_point is not None:
            self._draw(self._last_point, point)
            self._last_point = point

    def mouseReleaseEvent(self, event):
        was_cropping = self._stroke_mode == "crop"
        self._stroke_mode = None
        self._last_point = None
        if was_cropping:
            self._finish_crop_drag()
        if self.crop_mode:
            self._update_crop_cursor(event.position())
            return
        self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self._show_outline(True)

    def mouseDoubleClickEvent(self, event):
        is_left = event.button() == Qt.MouseButton.LeftButton
        hit = self._crop_hit(event.position()) if self.crop_mode else None
        if is_left and hit == frozenset({"move"}):
            self.cropConfirmed.emit()
            return
        self.mousePressEvent(event)

    def leaveEvent(self, event):
        self._show_outline(False)
        super().leaveEvent(event)

    def contextMenuEvent(self, event):
        event.accept()  # Right drag erases; suppress the context menu.

    def zoom(self, factor: float, anchor: QPointF | None = None):
        """Scale the view by factor, keeping the zoom level within limits.

        The scene point at anchor, in viewport coordinates, stays at the same
        viewport position. If anchor is None, the cursor position is used when
        the cursor is inside the viewport, and the viewport center otherwise.
        """
        if anchor is None:
            cursor = QPointF(self.viewport().mapFromGlobal(QCursor.pos()))
            cursor_in_viewport = QRectF(self.viewport().rect()).contains(cursor)
            anchor = (
                cursor
                if cursor_in_viewport
                else QRectF(self.viewport().rect()).center()
            )
        scene_anchor = self.mapToScene(anchor.toPoint())
        current = self.transform().m11()
        target = min(MAX_ZOOM, max(MIN_ZOOM, current * factor))
        self.scale(target / current, target / current)
        # Scroll so that scene_anchor returns to the anchor position.
        offset = self.mapFromScene(scene_anchor) - anchor.toPoint()
        horizontal = self.horizontalScrollBar()
        vertical = self.verticalScrollBar()
        horizontal.setValue(horizontal.value() + offset.x())
        vertical.setValue(vertical.value() + offset.y())

    def wheelEvent(self, event):
        # A trackpad two-finger scroll pans. A mouse wheel zooms. Trackpad
        # scrolls have a scroll phase. Mouse wheel events do not.
        is_touchpad = event.device().type() == QInputDevice.DeviceType.TouchPad
        has_scroll_phase = event.phase() != Qt.ScrollPhase.NoScrollPhase
        if is_touchpad or has_scroll_phase:
            self._pan_by_wheel(event)
            event.accept()
            return
        # Ignore events with a zero vertical delta instead of treating them as zoom out.
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom(WHEEL_ZOOM_BASE**delta, event.position())
        event.accept()

    def _pan_by_wheel(self, event):
        """Scroll the view by the wheel event's pixel delta."""
        delta = event.pixelDelta()
        if delta.isNull():
            # Some platforms report only angle delta. 120 units is one wheel notch.
            delta = event.angleDelta() / 4
        horizontal = self.horizontalScrollBar()
        vertical = self.verticalScrollBar()
        horizontal.setValue(horizontal.value() - delta.x())
        vertical.setValue(vertical.value() - delta.y())

    def viewportEvent(self, event):
        is_gesture = event.type() == QEvent.Type.NativeGesture
        if is_gesture and isinstance(event, QNativeGestureEvent):
            is_pinch = event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
            if is_pinch:
                self.zoom(1 + event.value(), event.position())
                return True
        return super().viewportEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setUnifiedTitleAndToolBarOnMac(True)
        self.setWindowTitle(APP_NAME)
        self.resize(1200, 800)
        self.canvas = Canvas()
        self.setCentralWidget(self.canvas)
        self.setAcceptDrops(True)

        self.path: Path | None = None
        # The Open dialog starts in the folder of the last opened file.
        self.open_dir = Path.home()
        self.rgba: np.ndarray | None = None
        self.undo_stack: list[np.ndarray] = []
        self.redo_stack: list[np.ndarray] = []
        self._thread: QThread | None = None

        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._set_crop_mode(False)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(160)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().setSizeGripEnabled(False)

        self.canvas.maskChanged.connect(self._update_actions)
        self._show_hint()
        self._update_actions()

    # Actions, menus, and toolbar

    def _action(self, text, slot, shortcut=None, icon=None, tip=None):
        action = QAction(text, self)
        if shortcut is not None:
            if isinstance(shortcut, list):
                action.setShortcuts([QKeySequence(k) for k in shortcut])
            else:
                action.setShortcut(QKeySequence(shortcut))
        if icon:
            action.setIcon(QIcon.fromTheme(icon))
        # Toolbar labels omit the ellipsis used in menu item names.
        action.setIconText(text.rstrip("…"))
        action.setToolTip(tip or text.rstrip("…"))
        if slot is not None:
            action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _build_actions(self):
        key = QKeySequence.StandardKey
        self.open_action = self._action("Open…", self.open_dialog, key.Open, "folder")
        self.reload_action = self._action(
            "Reload",
            self.reload,
            "Ctrl+R",
            "arrow.clockwise",
            "Reload the open file from disk (⌘R)",
        )
        self.save_action = self._action(
            "Save As…", self.save, key.SaveAs, "square.and.arrow.down"
        )
        self.overwrite_action = self._action(
            "Overwrite",
            self.overwrite,
            key.Save,
            "square.and.arrow.down.on.square",
            "Save over the open file (⌘S)",
        )
        self.close_file_action = self._action(
            "Close File", self.close_file, None, "xmark.circle", "Close the open file"
        )
        self.close_file_action.setIconText("Close")
        self.close_action = self._action("Close Window", self.close, key.Close)
        self.undo_action = self._action(
            "Undo", self.undo, key.Undo, "arrow.uturn.backward"
        )
        self.redo_action = self._action(
            "Redo", self.redo, key.Redo, "arrow.uturn.forward"
        )
        self.erase_action = self._action(
            "Erase Content",
            self.erase_content,
            ["Return", "Enter"],
            "wand.and.stars",
            "Erase painted content (Return)",
        )
        self.erase_action.setIconText("Erase")
        self.caption_action = self._action(
            "Remove Caption Bar",
            self.remove_caption_bar,
            "Ctrl+B",
            "text.below.photo",
            "Remove a Snapchat caption bar and its text (⌘B)",
        )
        self.clear_action = self._action(
            "Clear Paint", self.canvas.clear_mask, "Esc", "eraser", "Clear paint (Esc)"
        )
        self.crop_action = self._action(
            "Crop", None, "Ctrl+K", "crop", "Select an area to keep (⌘K)"
        )
        self.crop_action.setCheckable(True)
        self.crop_action.toggled.connect(self._set_crop_mode)
        # Return and Esc are shared with Erase Content and Clear Paint. Only one
        # action of each pair is enabled at a time, so the shortcuts don't conflict.
        # Apply Crop and Cancel Crop are visible only in crop mode.
        self.apply_crop_action = self._action(
            "Apply Crop",
            self.apply_crop,
            ["Return", "Enter"],
            "checkmark",
            "Crop to the frame (Return)",
        )
        self.cancel_crop_action = self._action(
            "Cancel Crop",
            lambda: self.crop_action.setChecked(False),
            "Esc",
            "xmark",
            "Cancel cropping (Esc)",
        )
        self.canvas.cropConfirmed.connect(self.apply_crop)
        self.larger_action = self._action(
            "Larger Brush",
            lambda: self.brush_slider.setValue(
                int(self.brush_slider.value() * 1.25) + 1
            ),
            "]",
        )
        self.smaller_action = self._action(
            "Smaller Brush",
            lambda: self.brush_slider.setValue(int(self.brush_slider.value() / 1.25)),
            "[",
        )
        self.zoom_in_action = self._action(
            "Zoom In",
            lambda: self.canvas.zoom(ZOOM_STEP),
            [QKeySequence(key.ZoomIn), QKeySequence("Ctrl+=")],
            "plus.magnifyingglass",
        )
        self.zoom_out_action = self._action(
            "Zoom Out",
            lambda: self.canvas.zoom(1 / ZOOM_STEP),
            key.ZoomOut,
            "minus.magnifyingglass",
        )
        self.fit_action = self._action("Zoom to Fit", self.canvas.fit, ["Ctrl+9", "0"])
        self.actual_size_action = self._action(
            "Actual Size", self.canvas.actual_size, "Ctrl+0"
        )
        self.minimize_action = self._action("Minimize", self.showMinimized, "Ctrl+M")
        self.about_action = self._action(f"About {APP_NAME}", self._about)
        self.about_action.setMenuRole(QAction.MenuRole.AboutRole)

    def _build_menus(self):
        bar = self.menuBar()
        file_menu = bar.addMenu("File")
        file_menu.addActions(
            [
                self.open_action,
                self.reload_action,
                self.close_file_action,
                self.close_action,
            ]
        )
        file_menu.addSeparator()
        file_menu.addActions([self.save_action, self.overwrite_action])

        edit_menu = bar.addMenu("Edit")
        edit_menu.addActions([self.undo_action, self.redo_action])
        edit_menu.addSeparator()
        edit_menu.addActions(
            [self.erase_action, self.caption_action, self.clear_action]
        )
        edit_menu.addSeparator()
        edit_menu.addActions(
            [self.crop_action, self.apply_crop_action, self.cancel_crop_action]
        )

        brush_menu = bar.addMenu("Brush")
        brush_menu.addActions([self.larger_action, self.smaller_action])

        view_menu = bar.addMenu("View")
        view_menu.addActions(
            [
                self.actual_size_action,
                self.fit_action,
                self.zoom_in_action,
                self.zoom_out_action,
            ]
        )

        window_menu = bar.addMenu("Window")
        window_menu.addAction(self.minimize_action)
        # On macOS, Qt moves the About action into the application menu.
        window_menu.addAction(self.about_action)

    def _build_toolbar(self):
        bar = QToolBar("Toolbar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        bar.setIconSize(QSize(18, 18))
        bar.toggleViewAction().setVisible(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(bar)

        bar.addActions(
            [
                self.open_action,
                self.reload_action,
                self.save_action,
                self.overwrite_action,
                self.close_file_action,
            ]
        )
        bar.addSeparator()
        bar.addActions([self.undo_action, self.redo_action])

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)

        bar.addActions(
            [self.crop_action, self.apply_crop_action, self.cancel_crop_action]
        )
        bar.addSeparator()
        bar.addWidget(self._brush_control())
        bar.addActions([self.clear_action, self.erase_action])
        bar.addSeparator()
        bar.addAction(self.caption_action)

    def _brush_control(self) -> QWidget:
        """Brush size slider, laid out like a toolbar item: control above, label below."""
        tip = "Brush size ([ and ])"
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(2, 400)
        self.brush_slider.setValue(self.canvas.brush_size)
        self.brush_slider.setFixedWidth(140)
        self.brush_slider.valueChanged.connect(self._set_brush)
        self.brush_label = QLabel()
        self.brush_label.setMinimumWidth(48)
        self._set_brush(self.canvas.brush_size)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.brush_slider)
        row.addWidget(self.brush_label)

        caption = QLabel("Brush Size")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = caption.font()
        font.setPointSize(QApplication.font(QToolButton()).pointSize())
        caption.setFont(font)

        column = QVBoxLayout()
        column.setContentsMargins(8, 0, 8, 0)
        column.setSpacing(0)
        column.addLayout(row)
        column.addWidget(caption)

        control = QWidget()
        control.setLayout(column)
        # Without a fixed width, the toolbar stretches the control into the gap.
        control.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        control.setToolTip(tip)
        return control

    def _reset_brush_size(self):
        """Set the brush size in image pixels so that it has the same diameter on
        screen at the current zoom level for every image."""
        scale = self.canvas.transform().m11()
        size = round(DEFAULT_BRUSH_SCREEN_SIZE / scale)
        # setValue clamps size to the slider range and calls _set_brush.
        self.brush_slider.setValue(size)

    def _set_brush(self, value):
        self.canvas.brush_size = value
        self.brush_label.setText(f"{value} px")

    def _show_hint(self):
        if self.rgba is None:
            self.statusBar().clearMessage()
        elif self.canvas.crop_mode:
            self.statusBar().showMessage(
                "Drag the frame's edges or corners, then press Return or "
                "double-click to crop. Press Esc to cancel."
            )
        else:
            self.statusBar().showMessage(
                "Paint over content, then press Return to erase it. "
                "Right-drag to erase paint."
            )

    def _update_actions(self):
        has_image = self.rgba is not None
        busy = self._thread is not None
        can_edit = has_image and not busy
        cropping = self.canvas.crop_mode
        can_paint = can_edit and not cropping
        can_crop = can_edit and cropping
        self.save_action.setEnabled(can_edit)
        self.overwrite_action.setEnabled(can_edit)
        self.undo_action.setEnabled(bool(self.undo_stack) and not busy)
        self.redo_action.setEnabled(bool(self.redo_stack) and not busy)
        self.clear_action.setEnabled(can_paint)
        self.erase_action.setEnabled(can_paint)
        self.caption_action.setEnabled(can_paint)
        self.crop_action.setEnabled(can_edit)
        self.apply_crop_action.setEnabled(can_crop)
        self.cancel_crop_action.setEnabled(can_crop)
        self.open_action.setEnabled(not busy)
        has_file = self.path is not None
        self.reload_action.setEnabled(has_file and not busy)
        self.close_file_action.setEnabled(has_file and not busy)
        for action in (
            self.zoom_in_action,
            self.zoom_out_action,
            self.fit_action,
            self.actual_size_action,
        ):
            action.setEnabled(has_image)
        self.canvas.enabled = not busy

    def _about(self):
        QMessageBox.about(
            self,
            f"About {APP_NAME}",
            f"<b>{APP_NAME}</b><p>Erase content and caption bars from images, and crop them.</p>"
            "<p>Inpainting uses the LaMa model (Apache 2.0).</p>",
        )

    # File handling

    def _confirm_discard(self) -> bool:
        """Ask to save unsaved changes. Return False if the user cancels."""
        if not self.isWindowModified():
            return True
        name = self.path.name if self.path else "the image"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f'Do you want to save the changes you made to "{name}"?')
        box.setInformativeText("Your changes will be lost if you don't save them.")
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        box.button(QMessageBox.StandardButton.Discard).setText("Don't Save")
        choice = box.exec()
        if choice == QMessageBox.StandardButton.Save:
            return self.save()
        return choice == QMessageBox.StandardButton.Discard

    def closeEvent(self, event):
        busy = self._thread is not None
        if busy or not self._confirm_discard():
            event.ignore()
        else:
            event.accept()

    def open_dialog(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", str(self.open_dir), IMAGE_FILTER
        )
        if path:
            self.open_path(Path(path))

    def reload(self):
        if self.path is None or not self._confirm_discard():
            return
        self.open_path(self.path)

    def close_file(self):
        if self.path is None or not self._confirm_discard():
            return
        self.crop_action.setChecked(False)
        self.path = None
        self.rgba = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.canvas.clear_image()
        self.setWindowFilePath("")
        self.setWindowTitle(APP_NAME)
        self.setWindowModified(False)
        self._show_hint()
        self._update_actions()

    def open_path(self, path: Path):
        image = QImage(str(path))
        if image.isNull():
            QMessageBox.warning(self, "Open Image", f'"{path.name}" can\'t be opened.')
            return
        self.crop_action.setChecked(False)
        self.path = path
        self.open_dir = path.parent
        self.rgba = qimage_to_rgba(image)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.canvas.set_image(image, reset_view=True)
        self._reset_brush_size()
        # The file path gives the title bar the file's name and proxy icon.
        self.setWindowTitle("")
        self.setWindowFilePath(str(path))
        self.setWindowModified(False)
        self._show_hint()
        self._update_actions()

    def save(self) -> bool:
        if self.path is None:
            return False
        default = self.path.with_stem(self.path.stem + "-cleaned")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Image", str(default), IMAGE_FILTER
        )
        if not path:
            return False
        return self._write(Path(path))

    def overwrite(self) -> bool:
        if self.path is None:
            return False
        return self._write(self.path)

    def _write(self, path: Path) -> bool:
        assert self.rgba is not None
        if not rgba_to_qimage(self.rgba).save(str(path)):
            QMessageBox.warning(self, "Save Image", f'"{path.name}" can\'t be saved.')
            return False
        self.path = path
        self.setWindowFilePath(str(path))
        self.setWindowModified(False)
        self.statusBar().showMessage(f"Saved {path.name}", 4000)
        return True

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and self._confirm_discard():
            self.open_path(Path(urls[0].toLocalFile()))

    # Editing

    def _set_rgba(self, rgba: np.ndarray):
        size_changed = self.rgba is None or self.rgba.shape != rgba.shape
        self.rgba = rgba
        self.canvas.set_image(rgba_to_qimage(rgba), reset_view=size_changed)

    def _commit(self, rgba: np.ndarray):
        """Replace the image with an edited version and record it for undo."""
        assert self.rgba is not None
        self.undo_stack.append(self.rgba)
        del self.undo_stack[:-UNDO_LIMIT]
        self.redo_stack.clear()
        self._set_rgba(rgba)
        self.setWindowModified(True)
        self._show_hint()
        self._update_actions()

    def undo(self):
        if self.undo_stack and self.rgba is not None:
            self.redo_stack.append(self.rgba)
            self._set_rgba(self.undo_stack.pop())
            self.setWindowModified(True)
            self._update_actions()

    def redo(self):
        if self.redo_stack and self.rgba is not None:
            self.undo_stack.append(self.rgba)
            self._set_rgba(self.redo_stack.pop())
            self.setWindowModified(True)
            self._update_actions()

    def _set_crop_mode(self, enabled: bool):
        self.canvas.set_crop_mode(enabled)
        self.apply_crop_action.setVisible(enabled)
        self.cancel_crop_action.setVisible(enabled)
        self._show_hint()
        self._update_actions()

    def apply_crop(self):
        if self.rgba is None:
            return
        rect = self.canvas.crop_rect()
        if rect is None:
            self.statusBar().showMessage("Drag to select the area to keep.", 4000)
            return
        height, width = self.rgba.shape[:2]
        is_full_image = rect.size() == QSize(width, height)
        self.crop_action.setChecked(False)
        if is_full_image:
            return
        result = self.rgba[
            rect.top() : rect.bottom() + 1, rect.left() : rect.right() + 1
        ]
        self._commit(result.copy())

    def erase_content(self):
        if self.rgba is None:
            return
        if not self.canvas.has_mask():
            self.statusBar().showMessage("Paint over the content to erase first.", 4000)
            return
        mask = self.canvas.mask_array()
        rgb = self.rgba[..., :3].copy()
        self._start(lambda: inpaint.inpaint(rgb, mask), "Erasing content…")

    def remove_caption_bar(self):
        if self.rgba is None:
            return
        rgb = self.rgba[..., :3].copy()
        self._start(
            lambda: caption_bar.remove_caption_bar(rgb), "Removing caption bar…"
        )

    def _start(self, operation: Callable[[], np.ndarray | None], message: str):
        self.statusBar().showMessage(message)
        self.progress.setVisible(True)
        self._thread = QThread(self)
        self._worker = Worker(operation)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_inpainted)
        self._worker.failed.connect(self._on_failed)
        self._thread.start()
        self._update_actions()

    def _finish_thread(self):
        assert self._thread is not None
        self._thread.quit()
        self._thread.wait()
        self._thread = None
        self._worker = None
        self.progress.setVisible(False)

    def _on_inpainted(self, rgb: np.ndarray | None):
        self._finish_thread()
        if rgb is None:
            self._show_hint()
            self._update_actions()
            QMessageBox.information(
                self,
                "The caption bar wasn't detected.",
                "Clear top and bottom edges across the full image width weren't "
                "found. To erase the caption bar or other content, paint over it "
                "and press Return.",
            )
            return
        assert self.rgba is not None
        result = self.rgba.copy()
        result[..., :3] = rgb
        self._commit(result)

    def _on_failed(self, message: str):
        self._finish_thread()
        self._show_hint()
        self._update_actions()
        QMessageBox.critical(self, "The content can't be erased.", message)


def _app_icon() -> QIcon:
    """Draw the app icon: an SF Symbol on a rounded square, in the macOS icon grid."""
    size = 1024
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    # macOS app icons use an 824 px rounded square centered in a 1024 px canvas.
    body = QRectF(100, 100, 824, 824)
    gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
    gradient.setColorAt(0, QColor(94, 92, 230))
    gradient.setColorAt(1, QColor(52, 120, 246))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawRoundedRect(body, 185, 185)
    symbol = QIcon.fromTheme("wand.and.stars").pixmap(512, 512)
    # SF Symbol pixmaps have a device pixel ratio of 2. Draw them at their pixel size.
    symbol.setDevicePixelRatio(1)
    tinted = QPixmap(symbol.size())
    tinted.fill(Qt.GlobalColor.transparent)
    tint = QPainter(tinted)
    tint.drawPixmap(0, 0, symbol)
    tint.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    tint.fillRect(tinted.rect(), Qt.GlobalColor.white)
    tint.end()
    painter.drawPixmap(QRectF(256, 256, 512, 512), tinted, QRectF(tinted.rect()))
    painter.end()
    return QIcon(pixmap)


def _set_macos_app_name():
    """Show the app name instead of "Python" in the menu bar and Dock."""
    if sys.platform != "darwin":
        return
    from Foundation import NSBundle  # ty: ignore[missing-module-member]

    info = NSBundle.mainBundle().infoDictionary()
    info["CFBundleName"] = APP_NAME


def main():
    _set_macos_app_name()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(_app_icon())
    window = MainWindow()
    window.show()
    if len(sys.argv) > 1:
        window.open_path(Path(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
