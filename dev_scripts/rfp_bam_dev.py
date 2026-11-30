from wfi_reference_pipeline.reference_types.boresight_alignment_matrix.boresight_alignment_matrix import (
    BAM_DELIVERIES,
    BoresightAlignmentMatrix,
)
from wfi_reference_pipeline.resources.make_dev_meta import MakeDevMeta
 
# Pick one entry from the BAM delivery history:
# "GROUND", "COMMISSIONING", "PFAC1", "CAR-86.15", "CAR-86.17"
bam_entry_key = "CAR-86.17"
bam_entry = BAM_DELIVERIES[bam_entry_key]
 
outfile = f'/PATH/TO/scratch/roman_wfi_bam_{bam_entry_key}.asdf'
 
tmp = MakeDevMeta(ref_type='BAM')
tmp.meta_bam.author = bam_entry["author"]
tmp.meta_bam.description = bam_entry["description"]
# Pedigree with the date range of the data (e.g. INFLIGHT 2026-10-13 2026-10-13).
# Set after construction because WFIMetadata only validates the pedigree keyword on init.
tmp.meta_bam.pedigree = bam_entry["pedigree"]
tmp.meta_bam.use_after = bam_entry["use_after"]
tmp.meta_bam.origin = 'STSCI/SOC'
# Common meta telescope ('ROMAN') and instrument name ('WFI') come from MakeDevMeta.
# The BAM is agnostic of the detector, so instrument.detector is always NOT_CONFIGURED.
 
# Boresight V2, V3 (arcsec) and V3 Y angle (deg).
# TODO: replace these placeholders with the measured values before delivery.
tmp.meta_bam.v2ref = bam_entry["v2ref"]
tmp.meta_bam.v3ref = bam_entry["v3ref"]
tmp.meta_bam.v3ideal_y_angle = bam_entry["v3ideal_y_angle"]
 
rfp_bam = BoresightAlignmentMatrix(meta_data=tmp.meta_bam,
                                   ref_type_data=bam_entry["bam_quaternion"],
                                   outfile=outfile,
                                   clobber=True)
rfp_bam.generate_outfile()
 
# see below for how to make a bam file for each delivery


from pathlib import Path
 
from wfi_reference_pipeline.reference_types.boresight_alignment_matrix.boresight_alignment_matrix import (
    BAM_DELIVERIES,
    BoresightAlignmentMatrix,
)
from wfi_reference_pipeline.resources.make_dev_meta import MakeDevMeta
from wfi_reference_pipeline.utilities import logging_functions
 
# configure a logging file
logging_functions.configure_logging("wfi_bam_creation")
 
write_path = Path('./') # Set the write path to be in the RFP scratch directory.
 
# Make one BAM file for each entry in the delivery history, oldest first:
# GROUND, COMMISSIONING, PFAC1, CAR-86.15, CAR-86.17
for bam_entry_key, bam_entry in BAM_DELIVERIES.items():
 
    # Fresh meta for each file. Common meta telescope ('ROMAN') and instrument name
    # ('WFI') come from MakeDevMeta, and instrument.detector is always NOT_CONFIGURED.
    tmp = MakeDevMeta(ref_type='BAM')
    tmp.meta_bam.author = bam_entry["author"]
    tmp.meta_bam.description = bam_entry["description"]
    # Pedigree with the date range of the data (e.g. INFLIGHT 2026-10-13 2026-10-13).
    # Set after construction because WFIMetadata only validates the pedigree keyword on init.
    tmp.meta_bam.pedigree = bam_entry["pedigree"]
    tmp.meta_bam.use_after = bam_entry["use_after"]
    tmp.meta_bam.origin = 'STSCI/SOC'
 
    # Boresight V2, V3 reference (arcsec) and V3 ideal Y angle (deg).
    tmp.meta_bam.v2ref = bam_entry["v2ref"]
    tmp.meta_bam.v3ref = bam_entry["v3ref"]
    tmp.meta_bam.v3ideal_y_angle = bam_entry["v3ideal_y_angle"]
 
    outfile = write_path / f'roman_bam_{bam_entry_key}.asdf'
 
    rfp_bam = BoresightAlignmentMatrix(meta_data=tmp.meta_bam,
                                       ref_type_data=bam_entry["bam_quaternion"],
                                       outfile=str(outfile),
                                       clobber=True)
    rfp_bam.generate_outfile()
    print('Made file -> ', outfile)
