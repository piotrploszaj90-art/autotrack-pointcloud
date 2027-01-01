# SPDX-License-Identifier: GPL-3.0-or-later
"""Interface language: English in the code, Polish when Blender is set to Polish."""

import bpy

from .translations_pl import POLISH


def tr(text):
    """The text in the language of Blender's interface."""
    try:
        translated = bpy.app.translations.pgettext_iface(text)
    except AttributeError:
        return text
    return translated if isinstance(translated, str) else text


def register():
    table = {(context, english): polish for english, polish in POLISH.items() for context in ("*", "Operator")}
    bpy.app.translations.register(__package__, {"pl_PL": table})


def unregister():
    bpy.app.translations.unregister(__package__)
