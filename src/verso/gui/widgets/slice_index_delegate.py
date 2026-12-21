"""The editable slice-index cell of the Overview and New Project tables."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget


class SliceIndexDelegate(QStyledItemDelegate):
    """Renders the slice-index cells as a subtle, editable input field.

    Slice index is the only editable column, so we outline each cell with a
    faint rounded "chip" — quiet at rest, filling and brightening on hover — to
    hint that the value can be changed without drawing the eye.  Selected rows
    defer to the default highlight so the chip never fights the selection.
    """

    _BORDER = QColor("#3f3f3f")
    _BORDER_HOVER = QColor("#3a6d99")
    _FILL_HOVER = QColor("#27414f")
    _TEXT = QColor("#d6d6d6")
    _TEXT_HOVER = QColor("#9fd0f2")

    def __init__(self, parent: QWidget, *, inset_x: int, inset_y: int) -> None:
        """``inset_x`` / ``inset_y``: pixels between the cell's edge and the chip."""
        super().__init__(parent)
        self._inset_x = inset_x
        self._inset_y = inset_y

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        # Let the base style paint the cell background (alternating bands and,
        # when selected, the highlight).  On a selected row we stop there so the
        # chip never competes with the selection colour.
        super().paint(painter, option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            return

        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        x, y = self._inset_x, self._inset_y
        chip = QRectF(option.rect).adjusted(x, y, -x, -y)
        painter.setPen(QPen(self._BORDER_HOVER if hovered else self._BORDER, 1))
        painter.setBrush(self._FILL_HOVER if hovered else Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(chip, 5, 5)

        painter.setPen(self._TEXT_HOVER if hovered else self._TEXT)
        painter.drawText(option.rect, Qt.AlignmentFlag.AlignCenter, index.data() or "")
        painter.restore()
