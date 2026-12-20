"""Output-kind badges shared by the Lab panels (§13.2).

Blocks declare an ``OutputKind`` — image (filter), mask (side-input producer),
or layers (terminal output). The block library and the pipeline editor paint a
small right-aligned badge per row so the three roles stay distinguishable at a
glance; the parameter panel reuses the same labels and hints for its header.
Labels and hints translate at call time, like the library's category labels.
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QModelIndex, QObject, QPersistentModelIndex, Qt
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
)

from pic_utils.blocks.api import OutputKind

__all__ = [
    "KIND_COLORS",
    "KindBadgeDelegate",
    "kind_hint",
    "kind_label",
]

_LABEL_SOURCES: dict[OutputKind, str] = {
    OutputKind.IMAGE: "image",
    OutputKind.MASK: "mask",
    OutputKind.LAYERS: "layers",
}

_HINT_SOURCES: dict[OutputKind, str] = {
    OutputKind.IMAGE: "filter — its output feeds the next step",
    OutputKind.MASK: "mask producer — side input; does not advance the image chain",
    OutputKind.LAYERS: "terminal — ends the chain; emits one result per layer",
}

KIND_COLORS: dict[OutputKind, QColor] = {
    OutputKind.IMAGE: QColor(130, 180, 130),
    OutputKind.MASK: QColor(214, 162, 66),
    OutputKind.LAYERS: QColor(112, 152, 214),
}


def kind_label(kind: OutputKind) -> str:
    """The translated badge text for ``kind`` ("image" / "mask" / "layers")."""
    return QCoreApplication.translate("KindBadge", _LABEL_SOURCES[kind])


def kind_hint(kind: OutputKind) -> str:
    """One line explaining what a block of this output kind does in a chain."""
    return QCoreApplication.translate("KindBadge", _HINT_SOURCES[kind])


def _as_output_kind(value: object) -> OutputKind | None:
    """Normalize a role value to an ``OutputKind``.

    Roles travel through ``QVariant`` (e.g. via a proxy model), which
    converts the ``StrEnum`` member to a plain ``str`` on the way back.
    """
    if isinstance(value, OutputKind):
        return value
    if isinstance(value, str):
        try:
            return OutputKind(value)
        except ValueError:
            return None
    return None


class KindBadgeDelegate(QStyledItemDelegate):
    """Paints the row text plus a right-aligned, colored output-kind badge.

    ``role`` is the model role that yields an ``OutputKind`` (or ``None``).
    The display text itself is left untouched, so models keep their plain
    names for tests and for activation logic.
    """

    def __init__(self, role: int, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._role = role

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionViewItem,
        index: QModelIndex | QPersistentModelIndex,
    ) -> None:
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        kind = _as_output_kind(index.data(self._role))
        name = opt.text
        opt.text = ""
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        painter.save()
        try:
            rect = opt.rect
            selected = bool(opt.state & QStyle.StateFlag.State_Selected)
            if kind is not None:
                label = kind_label(kind)
                badge_width = opt.fontMetrics.horizontalAdvance(label) + 8
                badge_rect = rect.adjusted(rect.width() - badge_width, 0, 0, 0)
                painter.setPen(KIND_COLORS[kind])
                painter.drawText(
                    badge_rect,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    label,
                )
                rect = rect.adjusted(0, 0, -badge_width - 6, 0)
            text_role = QPalette.ColorRole.HighlightedText if selected else QPalette.ColorRole.Text
            painter.setPen(opt.palette.color(text_role))
            elided = opt.fontMetrics.elidedText(
                name, Qt.TextElideMode.ElideRight, max(0, rect.width())
            )
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                elided,
            )
        finally:
            painter.restore()
