"""Export rules in the GUI: the editor, the one-line summary, the "export stopped" prompt.

Every text shown here comes from :data:`verso.engine.export_rules.RULES`, so the
dialog, the summary line in each export dialog and the messages always agree.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from PyQt6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from verso.engine.export_rules import (
    RULES,
    STOP,
    STOP_LABEL,
    ExportRules,
    ExportStopped,
    Step,
    rules_summary,
)

_HINT_STYLE = "color: #888; font-size: 11px;"


# Width of the wrapped text in the rules dialog. Fixed so each label can be
# given the height its wrapped text needs: Qt does not propagate a wrapped
# label's height through a group box, which otherwise clips the last lines.
_TEXT_WIDTH = 480


def _label(text: str, style: str = "", *, width: int | None = None) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    if style:
        label.setStyleSheet(style)
    if width is not None:
        label.setFixedWidth(width)
        label.setMinimumHeight(label.heightForWidth(width))
    return label


class ExportRulesDialog(QDialog):
    """Edit what every export does when a section is missing a step."""

    def __init__(self, rules: ExportRules, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export rules")
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.addWidget(
            _label(
                "These rules decide what happens when a section is missing a step. "
                "They are saved with the project and apply to every export. Each "
                "export records the rules it used.",
                width=_TEXT_WIDTH,
            )
        )

        self._fallback_buttons: dict[str, QRadioButton] = {}
        for rule in RULES:
            box = QGroupBox(rule.title)
            box_layout = QVBoxLayout(box)
            stop = QRadioButton(STOP_LABEL)
            fallback = QRadioButton(rule.fallback_label)
            group = QButtonGroup(box)
            group.addButton(stop)
            group.addButton(fallback)
            (stop if rules.stops(rule.step) else fallback).setChecked(True)
            box_layout.addWidget(stop)
            box_layout.addWidget(fallback)
            box_layout.addWidget(_label(rule.description, _HINT_STYLE, width=_TEXT_WIDTH))
            box_layout.addWidget(
                _label(f"Applies to: {rule.applies_to}.", _HINT_STYLE, width=_TEXT_WIDTH)
            )
            layout.addWidget(box)
            self._fallback_buttons[rule.setting] = fallback

        layout.addWidget(
            _label(
                "QuickNII and VisuAlign exports are not affected: they always write "
                "every section, with an anchoring only for saved alignments.",
                _HINT_STYLE,
                width=_TEXT_WIDTH,
            )
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def rules(self) -> ExportRules:
        """The rules as currently chosen in the dialog."""
        return ExportRules(
            **{
                rule.setting: rule.fallback
                if self._fallback_buttons[rule.setting].isChecked()
                else STOP
                for rule in RULES
            }
        )


class RulesSummary(QWidget):
    """One line in an export dialog: the rules that apply to it, with a Change… button.

    Args:
        rules: The project's current rules.
        uses: The steps the export depends on.
        edit_rules: Opens the rules editor; returns the new rules, or None if unchanged.
    """

    def __init__(
        self,
        rules: ExportRules,
        uses: Iterable[Step],
        edit_rules: Callable[[], ExportRules | None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rules = rules
        self._uses = frozenset(uses)
        self._edit_rules = edit_rules

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        self._text = _label("", _HINT_STYLE)
        change = QPushButton("Change…")
        change.setToolTip("Edit the export rules (also under Export ▸ Export rules…)")
        change.clicked.connect(self._on_change)
        layout.addWidget(self._text, 1)
        layout.addWidget(change)
        self._update_text()

    def set_uses(self, uses: Iterable[Step]) -> None:
        """Show the rules for a different set of steps (e.g. when an option changes)."""
        self._uses = frozenset(uses)
        self._update_text()

    def _on_change(self) -> None:
        rules = self._edit_rules()
        if rules is not None:
            self._rules = rules
            self._update_text()

    def _update_text(self) -> None:
        self._text.setText(f"If a step is missing: {rules_summary(self._rules, self._uses)}")


# What the user chose in the "export stopped" prompt.
CHANGE_RULES = "change"
SHOW_SECTIONS = "show"


def ask_after_export_stopped(parent: QWidget | None, stopped: ExportStopped) -> str | None:
    """Explain why the export rules stopped an export and ask what to do next.

    Returns :data:`CHANGE_RULES`, :data:`SHOW_SECTIONS`, or None for Cancel.
    """
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Export stopped")
    box.setText("The export rules stop this export.")
    hint = (
        "Change the export rules to continue without these steps, or show the "
        "sections in the Overview to fix them."
        if stopped.missing
        else "Save or discard the alignment edits, then export again."
    )
    box.setInformativeText(f"{stopped.counts()}\n\n{hint}")
    box.setDetailedText(str(stopped))
    change = (
        box.addButton("Change rules…", QMessageBox.ButtonRole.AcceptRole)
        if stopped.missing
        else None
    )
    show = box.addButton("Show sections", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    clicked = box.clickedButton()
    if change is not None and clicked is change:
        return CHANGE_RULES
    if clicked is show:
        return SHOW_SECTIONS
    return None
