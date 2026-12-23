# The faces this engine ships

Every file in this directory is one of the fonts a picture's text is drawn
from, byte for byte as the font kit ROOT 6.40 ships in its own `fonts/`
directory names in `TTF::SetTextFont`'s table (graf2d/graf/src/TTF.cxx): font
ids 0-3 and 13 the GNU FreeFont serif and sans, 4-7 TeX Gyre Heros, 8-11 GNU
FreeFont mono, 12 and 15 Adobe's Symbol, 14 Wingdings, 16-28 the STIX sizes,
29 Droid Sans Fallback. They are shipped here because a picture's pixels are
compared with pictures drawn from these exact outlines: no face installed on
a machine - Arial for TeX Gyre Heros on macOS, another release of STIX, a
Symbol of different widths - has both the same advances and the same curves,
so text drawn from it differs by a pixel and a shade almost everywhere.

Each file is free software, redistributed under its own licence, unchanged:

| File | Face | Origin | Licence |
|---|---|---|---|
| `texgyreheros-*.otf` | TeX Gyre Heros | GUST's TeX Gyre project, from CTAN | GPL-2.0-or-later with the font exception |
| `FreeSerif*.otf`, `FreeMono*.otf`, `FreeSansBold.otf` | GNU FreeFont | the GNU FreeFont project | GPL-3.0-or-later with the font exception (or GPLv2 at the recipient's choice) |
| `STIX*.otf` | STIX | the STIX font project | The SIL Open Font License, Version 1.1 |
| `symbol.ttf` | Symbol | Adobe's Symbol face as distributed with the URW/Afpl core font sets and every Linux distribution's `xfonts-scalable` | The licence accompanying Adobe's core font set: redistribution and use, with the copyright notice, is permitted |
| `wingding.ttf` | Wingdings | the open-source clone distributed with the URW/Afpl sets (`wingdings.ttf` in `gsfonts`) | GPL-2.0-or-later with the font exception, as `gsfonts` ships it |
| `DroidSansFallback.ttf` | Droid Sans Fallback | Google's Droid fonts, as shipped in `fonts-droid-fallback` | Apache License 2.0 |

The GPL-licensed faces bind nothing else in this engine: they are data
redistributed under the font exception, which exists exactly so a program
under any licence may draw with them.
