# Hair Curves Rotation

Rotate hair curves directly in Sculpt mode. The add-on adds two buttons under the toolbar.

## Requirements

* Blender 4.2 or newer

## Installation

1. Open Edit > Preferences > Get Extensions.
2. Open the dropdown menu in the top right corner and choose Install from Disk.
3. Select the add-on zip file.

## Usage

1. Select a Curves object and switch to Sculpt mode.
2. Click one of the two buttons under the toolbar:

   * Vertex Rotation (blue): rotates the individual vertex.
   * Line Rotation (orange): rotates every whole line.
   * Press Esc or right click for disable the button.



## Performance

* The rotation math is vectorized with NumPy. The cost of each mouse movement grows with the number of points in the curves object. It does not depend on the circle size.
* Each mirror axis doubles the work: one axis costs 2x, two axes 4x, three axes 8x.
* Points, selection and mirror settings are read once when a stroke starts. Changes made during a drag apply from the next stroke.
* On very dense hair (hundreds of thousands of points or more), dragging can feel slow. Most of that time is Blender re-evaluating the curves (modifiers, geometry nodes) after every change, which this add-on cannot speed up. Disabling heavy modifiers or geometry nodes in the viewport while rotating helps.
* Every stroke stores one undo step that contains the whole curves data. Memory use per step grows with hair density.

## License

GPL-3.0-or-later

