from __future__ import annotations
from .geometry import source_transform
from .luts import load_segment_colors
from .dataset import Dataset
from .shaders import grayscale_shader, RGB_SHADER

#def image_layer(ds, output_voxel_size, is_stereotaxic=True, color="white") -> dict:
#def label_layer(ds, is_stereotaxic=True, segment_colors=None, name=None) -> dict:


def make_label_layer(label_ds: Dataset, is_stereotaxic=True, segment_colors=None, name=None):
    if segment_colors is None:
        segment_colors = load_segment_colors("RCCF")
    if name is None:
        name = "{} {}".format(label_ds.runno, label_ds.contrast)
    xform = source_transform(label_ds.space_directions, label_ds.space_origin,label_ds.voxel_size,\
                             label_ds.voxel_size, is_stereotaxic=is_stereotaxic)
    rccf_label_layer = {
        "type": "segmentation",
        "source": {
            "url": label_ds.url,
            "transform": xform,
            "subsources": {"default": True, "bounds": False, "properties": True, "mesh": True},
            "enableDefaultSubsources": False,
        },
        "tab": "source",
        "selectedAlpha": 0.6,
        "notSelectedAlpha": 0.1,
        "ignoreNullVisibleSet": False,
        "name": name,
        "segmentColors": segment_colors,
    }
    return rccf_label_layer


# output_voxel_size will usually come from label_ds.voxel_size
def make_image_layer(data_ds: Dataset, output_voxel_size, is_stereotaxic=True, default_color: str|None=None):
    """sets up one data layer in a neuroglancer scene
    call this one for a typical scene with one volume
    called three times for color images (1x per channel)
        color_overlay should be None for RGB color images (like TDI_color) as it is only meant for coloring lightsheet images
    """
    image_layer = {
        "type": "image",
        "source": {
            "url": data_ds.url,
            "transform": source_transform(data_ds.space_directions, data_ds.space_origin,data_ds.voxel_size,output_voxel_size, is_stereotaxic=is_stereotaxic),
        },
        "tab": "rendering",
        "opacity": 1,
    }

    # edit the layer name
    # TODO: this solution will probably only work once, for DMBA, today (april 3 2025)
    if is_stereotaxic and "DMBA-LS" in data_ds.filename:  # use this as an indicator we are working with a DMBA atlas dataset
        # this is to solve an issue where lsfm datasets are getting named "DMBA-LS CD31" for example, omitting the individual's specimen ID number
        # ONLY RUN ON LSFM DATASETS
        spec_id = data_ds.filename.split("_")[1]
        image_layer["name"] = "{} {} {}".format(data_ds.runno, spec_id, data_ds.contrast)
    else:
        image_layer["name"] = "{} {}".format(data_ds.runno, data_ds.contrast)

    # update shader controls (default window and level)
    # range is range of data to be rendered on screen
    # window is range of the slider the user can use to edit the range in the GUI
    # data file is n5 file basename
    # assume it exists within freshscreen library -- the output dir (where we will write the output json)
    # TODO: i should also look at the s3 bucket to find the data. maybe i am updating a file that has already been deleted off the local bucket
    # useful for updating/reprocessing old data which may come to be necessary
    display_range = data_ds.display_range
    color = default_color if default_color is not None else data_ds.default_color
    if display_range is None:
        display_range = {"range": [0,1],"window":[0,1]}

    if data_ds.kind != "color":
        image_layer["shaderControls"] = {"normalized": display_range}
        image_layer["shader"] = grayscale_shader(color)
    else:
        image_layer["shaderControls"] = {
            "black": display_range["range"][0] / 255,
            "white": display_range["range"][1] / 255,
        }
        image_layer["shader"] = RGB_SHADER

    return image_layer
