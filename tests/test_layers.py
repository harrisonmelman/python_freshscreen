"""Unit tests for freshscreen.layers and Dataset. No data files needed."""
import os
import sys
import unittest
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from freshscreen.dataset import Dataset
from freshscreen import layers
from freshscreen.shaders import RGB_SHADER

# realistic enough default values
VOX = [3e-05, 3e-05, 3e-05]
DIRS = [[0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.03]]
ORIGIN = [-5.781819314176545, -7.65627873991258, -8.159648193862253]

DWI = Dataset(filename="15mo-WT-M_N02_dwi.n5", runno="15mo-WT-M", contrast="dwi", kind="image",
              url="n5://example/15mo-WT-M_N02_dwi.n5/setup0/timepoint0/", voxel_size=VOX,
              space_directions=DIRS, space_origin=ORIGIN,
              display_range={"range": [0, 6000], "window": [0, 9000]}, age="15mo")

# replace() copies a dataclass and changes only the fields you name
COLOR = replace(DWI, filename="15mo-WT-M_N07_gqi-color.n5", contrast="gqi-color", kind="color",
                display_range={"range": [1, 116], "window": [0, 255]})
LABELS = replace(DWI, filename="15mo-WT-M_N90_RCCF_labels.precomputed", contrast="labels",
                 kind="labels", url="precomputed://example/labels.precomputed", display_range=None)

class ImageLayerTests(unittest.TestCase):
    # assertions are things that I know should be true based on how I set them above
    # if any of them fail I know there is some failure in the code
    def test_grayscale(self):
        layer = layers.make_image_layer(DWI, VOX)
        self.assertEqual(layer["type"], "image")
        self.assertEqual(layer["name"], "15mo-WT-M dwi")
        self.assertEqual(layer["shaderControls"], {"normalized": DWI.display_range})
        self.assertNotEqual(layer["shader"], RGB_SHADER)

    def test_color_keeps_black_and_white(self):
        layer = layers.make_image_layer(COLOR, VOX)
        self.assertEqual(layer["shader"], RGB_SHADER)
        self.assertEqual(layer["shaderControls"], {"black": 1 / 255, "white": 116 / 255})

    def test_stereotaxic_changes_translation_only(self):
        a = layers.make_image_layer(DWI, VOX, is_stereotaxic=True)["source"]["transform"]["matrix"]
        b = layers.make_image_layer(DWI, VOX, is_stereotaxic=False)["source"]["transform"]["matrix"]
        self.assertEqual([r[:3] for r in a], [r[:3] for r in b])   # same rotation
        self.assertNotEqual([r[3] for r in a], [r[3] for r in b])  # different offset


class LabelLayerTests(unittest.TestCase):
    def test_defaults_to_rccf(self):
        layer = layers.make_label_layer(LABELS)
        self.assertEqual(layer["type"], "segmentation")
        self.assertEqual(layer["name"], "15mo-WT-M labels")
        from freshscreen.luts import load_segment_colors
        self.assertEqual(layer["segmentColors"], load_segment_colors("RCCF"))

    def test_custom_colors_and_name(self):
        layer = layers.make_label_layer(LABELS, segment_colors={"5": "#ff0000ff"}, name="AD change")
        self.assertEqual(layer["segmentColors"], {"5": "#ff0000ff"})
        self.assertEqual(layer["name"], "AD change")

    def test_layers_do_not_share_dicts(self):
        a, b = layers.make_label_layer(LABELS), layers.make_label_layer(LABELS)
        a["source"]["transform"]["matrix"][0][3] = 999
        self.assertNotEqual(b["source"]["transform"]["matrix"][0][3], 999)



class DatasetTests(unittest.TestCase):
    def test_round_trip(self):
        self.assertEqual(Dataset.from_dict(DWI.to_dict()), DWI)

    def test_round_trip_through_json(self):
        import json
        self.assertEqual(Dataset.from_dict(json.loads(json.dumps(DWI.to_dict()))), DWI)


if __name__ == "__main__":
    unittest.main()