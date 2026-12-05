#pragma once
#include <QString>

// --tour <script.json> <outdir>: the real MainWindow driven from a JSON screenplay, for a video of the program at work.
//
// Every step enters the window where a person's does: key events into the AI command line and the status bar's
// X Y Z fields, the click of Execute and Apply, a toolbar or menu action, a row of the run table or the model
// tree made current, a check box of the model tree, the rule pack combo's choice, the Open document path without its
// file dialog, the viewport's camera. After each change the window is grabbed (QWidget::grab, the --demo-shot
// path) and saved under <outdir>/frames; <outdir>/timeline.json says when each frame starts and what each step
// did. Nothing is drawn onto a frame here except what a screen would show and the grab leaves out: a dialog the
// program itself opened, pasted where it sits over the window, and the viewport's last picture while a route
// command holds its updates off (Tour::grabWindow has the measurement). Captions, cuts and the pointer belong to
// scripts/tour_video.py: a tour presses the widgets itself, so no frame holds a pointer, and the edit draws one
// at the places the timeline says were pressed or typed into (it rests in the view while the camera moves).
//
// A tour takes nothing from the desktop it runs on and nothing from the person at it: the window and its dialogs
// are shown without activation (the window may sit off the screen, and its dialogs open over it), and keys and
// mouse buttons from the window system are dropped. Only the screenplay drives the window.
//
// Two clocks. Choreography (typing, camera moves, pauses) runs on the video's clock, <fps> frames a second, however
// long a grab takes. Typed text takes as long as its "cps" says, but the beat from key to key is uneven, as a
// hand's is (key_beats in tour.cpp), and the answer to an input dialog goes in key by key. The program's own work
// (a parse, a route, a file load, a re-check) is timed on the wall clock and shown for that long; a step may carry
// show_ms to shorten a long wait, and then wall_ms in the timeline is what it really took.
//
// A step's "expect" is checked against the window after it; a mismatch stops the tour (exit 2), so a video cannot
// show something the program did not do. The fps label is hidden: under a tour it would show the grab rate.
// Refuses to start with ANTHROPIC_API_KEY set unless the script says "allow_llm": true.
int run_tour(const QString& script_path, const QString& out_dir);
