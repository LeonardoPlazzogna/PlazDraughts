PlazDraughts 1.0 for CheckerBoard
=================================

An Italian draughts engine that learned by playing against itself: a neural
network (run B's champion, after 200 cycles and 80,000 games) and a Monte
Carlo tree search. It is the same engine that plays on the PlazDraughts site.

Needs
-----
- 64-bit Windows 10 or 11.
- 64-bit CheckerBoard, by Martin Fierz: https://www.fierz.ch/download.php
  ("CheckerBoard 1.72 64-bit"). The 32-bit version cannot load this engine.
No graphics card needed: it runs on the processor. Nothing else to install:
the network is inside plazdraughts64.dll.

Installing
----------
1. Copy plazdraughts64.dll into CheckerBoard's "engines" folder, usually
   C:\Program Files\CheckerBoard64\engines (Windows asks for administrator
   permission).
2. Open CheckerBoard and choose "Engine > Select...": make PlazDraughts the
   primary engine. The engine tells CheckerBoard it plays Italian draughts.
3. With "Level", choose how long it thinks about each move.

How it thinks
-------------
- It uses about nine tenths of the time per move set with "Level": more time,
  more simulations, stronger play. A recent laptop does from a few hundred to
  more than a thousand a second.
- CheckerBoard's "Play now" button makes it move at once.
- The status bar shows its move, the share of the search it got, the
  simulations done and the score it expects.
- It always plays the most searched move: the same position, the same move.
- No opening book and no endgame database: it plays everything by itself.

Strength
--------
Against Kingsrow Italian, one of the strongest programs for Italian draughts,
it does not win: even with Kingsrow slowed to a hundredth of a second a move,
it draws some of the games and loses the others.

Licence
-------
MIT (LICENSE.txt), (c) 2026 Leonardo Plazzogna. The file also contains parts
of the MinGW-w64 compiler's libraries: their licences are in THIRD-PARTY.txt.

Code and documentation: https://github.com/LeonardoPlazzogna/PlazDraughts
