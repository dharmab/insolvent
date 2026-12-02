# Insolvent Image Editor

A tiny image editor for quick edits. Faster than opening a real editor like Affinity or Krita, for the most common edits in my workflows.

The name is a pun of "inpainting" and "solvent" (as in the chemicals used to clean a painting), in addition to a joke about how apps like this have no monetary value anymore because anyone can vibe-code them on demand for a few dollars.

## Features

- Crop
- Inpainting-based eraser
- Automated removal of caption bars (e.g. from Snapchat)
- Undo and Redo
- Fast buttons for saving and loading a scratch image. Real editors will make you go through multiple clicks to reexport an image or load changes from disk, Insolvent has one-click buttons for this.
- Native look and feel on macOS

## Usage

`uv run insolvent`

First use automatically downloads a ~200MB LaMa model from the [sanster/models](https://github.com/sanster/models) repository for inpainting.
