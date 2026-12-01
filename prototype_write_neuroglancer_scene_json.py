# because I wrote some things (type hints) on my local computer python 3.13 that 3.9 doesnt understand
from __future__ import annotations
"""Scene building and S3 lookups that have not moved into the freshscreen package yet.

The helpers this module used to define now live in freshscreen/ and are re-exported
here, so existing callers (prepare1image.py, make_displayJSON.py, the tests) keep working.
"""
from __future__ import annotations
import glob
import logging
import os
import subprocess
import sys
from pathlib import Path

from freshscreen import ingest
from freshscreen import layers
from freshscreen.config import RCLONE, TEMP_DIR
from freshscreen.contrasts import get_default_color_overlay
from freshscreen.geometry import get_crossSectionScale_factor
from freshscreen.naming import get_contrast_from_filename, get_runno_from_filename, pathjoin
from freshscreen.output import  write_freshscreen_display_json
from freshscreen.dataset import Dataset
from freshscreen.luts import convert_lut_file



def make_scene(scene_layers: list, voxel_sizes: list, cross_section_scale: float):
    """returns the dict for a full neuroglancer scene. layers[0] must be the image layer, which is what opens in the side panel"""
    return {
        "dimensions": {axis: [size, "m"] for axis, size in zip("xyz", voxel_sizes)},
        "position": [0, 0, 0],
        "crossSectionScale": cross_section_scale,
        "projectionScale": 2048,
        "layers": scene_layers,
        "selectedLayer": {"size": 677, "visible": True, "layer": scene_layers[0]["name"]},
        "layout": "4panel",
    }


def single_image_scene(data_ds: Dataset, label_ds: Dataset, is_stereotaxic=True, overlay_layers=None, color_overlay: str|None=None):
    """Function to build the scene for our most typical use case: one image volume and one labelset
        inputs:
        data_file -- name of the root folder of data file, as it sits on S3
        label_precomputed_file -- name of the root folder of label file, as it sits on S3
        data_nhdr -- path to nhdr file for the data. necessary to pull metadata from
        label_nhdr -- analogous to data_nhdr for label_precomputed_file
        n5_dir -- local folder holding data_file, used to compute the default display range
        is_stereotaxic -- boolean whether to offset the volume to be centered at Bregma
        overlay_layers -- optional list of lookup table file paths to color the labels with

        returns a dict that represents the neuroglancer scene. writing it is left to the caller


        assumptions:
        - the data is stored on the d3mof5o AWS S3 bucket and follows all freshscreen organization conventions
        - file (actually a directory) ends in .precomputed or .n5. will infer which one it is based on the extension

        - layer[0] is image volume
        - layer[1] is segmentation volume
        - any statistical overlay layers come after that"""

    """function to write json for our most typical use case: two layers
        1) the contrast of interest
            different for each contrast
            need to update:
                filepath
                contrast window/range
                transform matrix
                input/output dimensions (out_dims should always be MRI resolution)
                name
                opacity -- ?
                shader - volume only
                shader controls - volume only
        2) labelset
            one for each SPECIMEN. should be the same parameters for all (except origin transform)"""

    scene_layers = []
    scene_layers.append(layers.make_image_layer(data_ds, label_ds.voxel_size, is_stereotaxic=is_stereotaxic, default_color=color_overlay))
    scene_layers.append(layers.make_label_layer(label_ds, is_stereotaxic=is_stereotaxic))

    ###**************####
    # create statistical overlay layers
    ###**************####
    # take in a list of lookup tables
    # for each, copy RCCF labels layer into a new layer
    # update the lookup table
    # will use the same label precomputed file for all
    # if overlay_layers is None, it is replaced by empty list, which is loopable
    overlay_layers = overlay_layers or []
    for lut_file in overlay_layers:
        lut_dict = convert_lut_file(lut_file)
        name = Path(lut_file).stem
        new_layer = layers.make_label_layer(label_ds, is_stereotaxic=is_stereotaxic, segment_colors=lut_dict, name=name)
        new_layer["visible"] = False  # this makes this layer off by default
        new_layer["opacity"] = 0.5    # unsure if i want to keep this line
        scene_layers.append(new_layer)

    data = make_scene(scene_layers, label_ds.voxel_size, get_crossSectionScale_factor(data_ds.voxel_size[0]))

    logging.debug("final form of data dict: \n{}".format(data))
    return data


def write_grayscale_json(data_ds: Dataset, label_ds: Dataset, output_file: str, is_stereotaxic=True, overlay_layers=None, color_overlay: str|None=None):
    """builds the scene for one image volume and writes it to output_file as a freshscreen display json

    the n5 file is expected to be in the same folder as output_file."""
    scene = single_image_scene(data_ds, label_ds, is_stereotaxic=is_stereotaxic, overlay_layers=overlay_layers, color_overlay=color_overlay)
    write_freshscreen_display_json(scene, data_ds.filename, output_file)


# !!! this one ONLY gets heirarchial data from freshscreen.
# lsd only gets folders. this will only get .n5 and .precomputed datasets
# will not edit right now, will handle nhdr find code solely in the find_nhdr_file function
def get_file_list_from_freshscreen(spec_id_fresh: str, contrast_list=None):
    # on windows i had to split this up because pipes are playing funny (read: not working). do not fully understand why.
    # TODO: test this doesn't break everything on mac
    # i think that i need to do with open... several times because i am usig the command line to read from the file (with grep and awk). python having the file open locks it from other prying eyes. there MIGHT(??) be a work around to this
    # this is the full command as you would run it on the command line
    # TODO: also, subprocess.run takes stdin as an argument. i am supposed to be able to pass a file handle to it, but that isn't working. that might be mroe reliable then what i am currently doing+
    #cmd_str="{} lsd freshscreen:d3mof5o | grep {} | awk '{{print $5}}'".format(RCLONE, spec_id_fresh)
    contrast_list = contrast_list or []
    cmd_str="{} lsd freshscreen:d3mof5o".format(RCLONE)
    a=subprocess.run(cmd_str, shell=True, capture_output=True)
    temp_file_list = TEMP_DIR / "subprocess_output"
    with open(temp_file_list, "w+b") as f:
        f.write(a.stdout)

    # filter for desired specimen_id (DMBA is a spec id)
    cmd_str = "grep {} {}".format(spec_id_fresh, temp_file_list)
    a=subprocess.run(cmd_str, capture_output=True)
    with open(temp_file_list, "w+b") as f:
        f.write(a.stdout)

    # "parallel" grep calls on the spec_id_fresh filtered filelist. calling grep in series act as an AND filter
    if len(contrast_list) > 0:
        # ALWAYS want to have the label file in the returned list because that is used in any case. if we are filtering, add label
        contrast_list.append("label")
        captured_output = []
        for contrast in contrast_list:
            cmd_str = "grep {} {}".format(contrast, temp_file_list)
            a=subprocess.run(cmd_str, capture_output=True)
            captured_output.append(a)
        with open(temp_file_list, "w+b") as f:
            for a in captured_output:
                f.write(a.stdout)

    cmd_str = "awk '{{print $5}}' {}".format(temp_file_list)
    a=subprocess.run(cmd_str, capture_output=True)
    with open(temp_file_list, "w+b") as f:
        f.write(a.stdout)

    filelist = a.stdout.decode("utf-8").split("\n")
    return filelist


def process_one_image(n5_filepath: str, output_dir: str, data_nhdr_file: str, label_nhdr_file: str,\
                    label_precomputed_file: str|None=None, is_stereotaxic=True, overlay_layers=None, color_overlay: str|None=None):
    """Setup Neuroglancer scene and write the Freshscreen display JSON for one n5 file

    n5_file = full file path to the n5 file in local storage (within B:/freshscreen_library probably)
    output_dir = directory to write the resulting json file
    data_nhdr_file = data nhdr file with freshscreen naming
    label_nhdr_file = label nhdr file with freshscreen naming
    label_precomputed_file = filename of precomputed label file as found on AWS S3. This file must already be uploaded to s3 to work.
    """
    # these are the types of files we DO NOT want to process here
    # labels are included here because they will never be presented on their own, only as a layer with other files
    if not n5_filepath or n5_filepath is None:
        return
    if "label" in os.path.basename(n5_filepath).lower():
        return
    if "gre" in os.path.basename(n5_filepath).lower():
        return



    output_file = pathjoin(output_dir, "{}.json".format(os.path.basename(n5_filepath)))

    volume_dataset = ingest.dataset_from_files(n5_filepath, data_nhdr_file)
    label_dataset = ingest.labelset_from_files(label_nhdr_file, label_precomputed_file)

    logging.info("PROCESSING FOLLOWING JOB:")
    logging.info("\tfilename = {}".format(n5_filepath))
    logging.info("\tlabel_precomputed_file = {}".format(label_precomputed_file))
    logging.info("\toutput_file = {}".format(output_file))
    # TODO: this function is probably redundant, refactor
    write_grayscale_json(volume_dataset, label_dataset, output_file, is_stereotaxic=is_stereotaxic, overlay_layers=overlay_layers, color_overlay=color_overlay)


def process_one_image_from_s3(n5_name: str, label_precomputed_name: str, output_dir: str,
                              is_stereotaxic=True, overlay_layers=None, color_overlay: str|None=None):
    """Same as process_one_image, but reads everything from S3, so no local freshscreen library is needed

    n5_name = S3 basename of the n5, e.g. 15mo-WT-M_N02_dwi.n5
    label_precomputed_name = S3 basename of the labels, e.g. 15mo-WT-M_N90_RCCF_labels.precomputed
    output_dir = local directory to write the display json into (uploading it is a separate step)

    Geometry comes from the _M4D.nhdr uploaded next to each dataset. The display range comes from one
    small pyramid level cached in CACHE_DIR (see freshscreen/s3.py).
    """
    n5_name = os.path.basename(n5_name.rstrip("/"))
    if "label" in n5_name.lower() or "gre" in n5_name.lower():
        return
    output_file = pathjoin(output_dir, "{}.json".format(n5_name))
    volume_dataset = ingest.dataset_from_s3(n5_name)
    label_dataset = ingest.labelset_from_s3(label_precomputed_name)
    logging.info("PROCESSING %s from S3 -> %s", n5_name, output_file)
    write_grayscale_json(volume_dataset, label_dataset, output_file, is_stereotaxic=is_stereotaxic, overlay_layers=overlay_layers, color_overlay=color_overlay)


def loop_through_specimen_in_freshscreen(spec_id: str, output_dir: str, nhdr_dir: str, label_precomputed_file: str|None=None, contrast_list=None, is_stereotaxic=True):
    """loops through all n5 or precomputed files in s3 connected to the provided specimen id.  Skips over color files"""

    spec_id_fresh = spec_id.replace("_", "-") # follows freshscreen specifications i.e. no underscores allowed
    contrast_list = contrast_list or []
    filelist = get_file_list_from_freshscreen(spec_id_fresh, contrast_list)
    print(filelist)

    if label_precomputed_file is None:
        # if user does not provide label file, loop through s3 bucket to try and find it. returns if cannot find
        for f in filelist:
            if "label" in f.lower():
                label_precomputed_file = f
                break
        if label_precomputed_file is None:
            logging.warning("cannot find a label file in s3 for specimen {}".format(spec_id_fresh))
            return None
    for filename in filelist:
        runno = get_runno_from_filename(filename)
        contrast = get_contrast_from_filename(filename)
        color_overlay = get_default_color_overlay(filename)
        print("contrast == {}".format(contrast))
        if "color" in filename.lower():
            # then we take the dwi nhdr and use that
            # the transform matrix will still be valid but voxel sizes NOT NECESSARILY
            # later we read vox size directly from the color nhdr
            # this is done because the pynrrd library fails to read in color nhdr files with channels split into separate raw files
            # TODO: finish improving James' nrrd reader replacement and universally use that one
            contrast="dwi"
        data_nhdr_file = glob.glob(pathjoin(nhdr_dir, "*{}*_{}.nhdr".format(runno, contrast)))
        if len(data_nhdr_file) == 0:
            # then maybe the files do not have a runno in the name (light lightsheet). search for spec_id instead
            # 2/23/24 removed the * between contrast and .nhdr; was too generous and picks up things like DMBA_dwi_bregma_update_test.nhdr
            data_nhdr_file = glob.glob(pathjoin(nhdr_dir, "*{}*_{}.nhdr".format(spec_id, contrast)))
        if len(data_nhdr_file) != 1:
            logging.error("found zero or multiple nhdr files for {} {}. do not know what to do.\n\t{}".format(spec_id, contrast, data_nhdr_file))
            return
        # WARNING: glob still throws backslashes in...
            # this is because under the hood it still uses os.path.join() and os.path.sep WILL end up in your path outputted by glob
        data_nhdr_file = data_nhdr_file[0].replace("\\","/")
        if not os.path.isfile(data_nhdr_file):
            logging.error("cannot find data nhdr locally: {}".format(data_nhdr_file))
            exit()
        label_nhdr_file = glob.glob(pathjoin(nhdr_dir,"labels","*", "*{}*label*.nhdr".format(runno)))
        if len(label_nhdr_file) == 0:
            logging.error("cannot find a relevant label nhdr file for {}.".format(spec_id))
            exit()
        label_nhdr_file = label_nhdr_file[0].replace("\\","/")
        if not os.path.isfile(label_nhdr_file):
            logging.error
        process_one_image(filename, output_dir, data_nhdr_file, label_nhdr_file, label_precomputed_file, is_stereotaxic=is_stereotaxic,color_overlay=color_overlay)


#******!*!*!*!*!*!*!*!*!*!*!*!!*****************#
# MAIN with command line arguments
#******!*!*!*!*!*!*!*!*!*!*!*!!*****************#
# WARNING: main is not currently used in the pipeline. process_one_image is called straight from $WORKSTATION_CODE/shared/Freshscreen_codes/prepare1image.py (harry)
# the real-data test that used to live here is now tests/test_scenes.py
def main():
    is_stereotaxic=True
    #Set variable to None if you want to search S3
    label_precomputed_file="DMBA_RCCF_labels.precomputed"
    #label_precomputed_file=None
    logging.getLogger().setLevel(logging.INFO)
    if len(sys.argv) > 2:
        # i am not even using project_code
        project_code = sys.argv[1]
        specimen_id = sys.argv[2]
        if len(sys.argv) > 4:
            # then I do not want to use the typical R drive organization, instead pass an nhdr_dir(input) and out_dir
            nhdr_dir = sys.argv[3]
            output_dir = sys.argv[4]
        else:
            nhdr_dir = "Q:/{}/{}/Aligned-Data".format(project_code, specimen_id)
            output_dir = "S:/freshscreen_library/json_display_files/{}".format(specimen_id)
        # TODO: smartly determine what system we are on. windows or mac? -- should always be citrix really
        contrast_list=["dwi","gqi-color"]
        loop_through_specimen_in_freshscreen(specimen_id, output_dir, nhdr_dir, contrast_list=contrast_list, is_stereotaxic=is_stereotaxic, label_precomputed_file=label_precomputed_file)
    else:
        logging.warning("Not enough input arguments. Requires project_code, specimen_id, and nhdr_dir as positional arguments")


if __name__ == "__main__":
  main()
